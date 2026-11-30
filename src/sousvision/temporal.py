"""Causal temporal step recogniser over frozen 1 fps frame features.

The logistic regression in `classifier.py` sees a 3 s pooled window and nothing
else, so it cannot use where the cook is in the recipe or how long the current
step has lasted. Offline segmentation models (MS-TCN, and the conv plus local
attention backbone of GTG2Vid, ICCV 2025) do, but they look at future frames.
This module is a causal version of that idea, written from the papers' ideas
(no code copied):

* a 1x1 input projection, then stacked residual dilated 1-D convolutions
  (kernel 3, dilation 1, 2, 4, ...) padded on the left only, so frame t sees
  frames t - R + 1 .. t and never the future;
* optionally a causal local self-attention block over the last W frames, with a
  learned bias per relative offset;
* optionally more refinement stages (MS-TCN): each takes the softmax of the
  previous stage and is also causal.

Loss: frame cross entropy plus the MS-TCN smoothing loss (truncated MSE between
log probabilities of neighbouring frames), on labelled frames only. Error frames
and unknown actions carry label -1 and are masked out.

`TemporalScorer` follows the Scorer protocol (labels, probs, anomaly, reset).
Live, it keeps the last R embeddings in a rolling buffer and runs the network on
that buffer; because every layer is causal with receptive field R, the last
output equals the offline output at that frame (tests check this).

torch is imported lazily by the functions that need it, so importing this
module costs nothing when torch is absent.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def _l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


@dataclass
class TemporalConfig:
    layers: int = 8           # dilated layers per stage; dilation 2**i
    width: int = 64           # channels
    stages: int = 1           # 1 = prediction stage only; >1 adds MS-TCN refinement stages
    refine_layers: int = 6    # layers in each refinement stage
    attn_window: int = 0      # causal local attention over the last W frames; 0 = off
    heads: int = 4
    kernel: int = 3
    dropout: float = 0.3      # inside residual layers
    in_dropout: float = 0.5   # channel dropout on the input features
    max_dilation: int = 0     # cap on dilation (0 = no cap); keeps the receptive field bounded

    def dilations(self, n: int) -> list[int]:
        d = [2 ** i for i in range(n)]
        return [min(x, self.max_dilation) for x in d] if self.max_dilation > 0 else d

    def receptive_field(self) -> int:
        """Frames (current included) that one output depends on."""
        span = sum((self.kernel - 1) * d for d in self.dilations(self.layers))
        span += max(self.attn_window - 1, 0)
        span += (self.stages - 1) * sum((self.kernel - 1) * d for d in self.dilations(self.refine_layers))
        return span + 1


def build_model(cfg: TemporalConfig, in_dim: int, n_classes: int):
    """A torch nn.Module mapping (B, T, in_dim) -> list of (B, T, n_classes) logits, one per stage."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CausalResidual(nn.Module):
        def __init__(self, ch, dilation, kernel, dropout):
            super().__init__()
            self.pad = (kernel - 1) * dilation
            self.conv = nn.Conv1d(ch, ch, kernel, dilation=dilation)
            self.out = nn.Conv1d(ch, ch, 1)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):  # (B, C, T)
            h = F.relu(self.conv(F.pad(x, (self.pad, 0))))
            return x + self.drop(self.out(h))

    class CausalLocalAttention(nn.Module):
        """Frame t attends to frames t - W + 1 .. t (frames before the start are masked)."""

        def __init__(self, ch, window, heads, dropout):
            super().__init__()
            self.w, self.h = window, heads
            self.norm = nn.LayerNorm(ch)
            self.qkv = nn.Linear(ch, 3 * ch)
            self.proj = nn.Linear(ch, ch)
            self.bias = nn.Parameter(torch.zeros(heads, window))  # per relative offset
            self.drop = nn.Dropout(dropout)

        def forward(self, x):  # (B, T, C)
            B, T, C = x.shape
            W, H, dh = self.w, self.h, C // self.h
            q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
            # keys and values for the window ending at t: left pad W - 1, unfold over time
            k = F.pad(k, (0, 0, W - 1, 0)).unfold(1, W, 1)  # (B, T, C, W)
            v = F.pad(v, (0, 0, W - 1, 0)).unfold(1, W, 1)
            q = q.view(B, T, H, dh)
            k = k.reshape(B, T, H, dh, W)
            v = v.reshape(B, T, H, dh, W)
            att = torch.einsum("bthd,bthdw->bthw", q, k) / dh ** 0.5 + self.bias[None, None]
            # window slot j of frame t holds frame t - W + 1 + j; mask slots before frame 0
            pos = torch.arange(T, device=x.device)[:, None] - (W - 1) + torch.arange(W, device=x.device)[None]
            att = att.masked_fill((pos < 0)[None, :, None, :], float("-inf"))
            out = torch.einsum("bthw,bthdw->bthd", att.softmax(-1), v).reshape(B, T, C)
            return x + self.drop(self.proj(out))

    class Stage(nn.Module):
        def __init__(self, in_ch, n_layers, attn, first):
            super().__init__()
            self.in_drop = nn.Dropout1d(cfg.in_dropout) if first and cfg.in_dropout > 0 else nn.Identity()
            self.inp = nn.Conv1d(in_ch, cfg.width, 1)
            self.layers = nn.ModuleList(CausalResidual(cfg.width, d, cfg.kernel, cfg.dropout)
                                        for d in cfg.dilations(n_layers))
            self.attn = (CausalLocalAttention(cfg.width, attn, cfg.heads, cfg.dropout)
                         if attn > 0 else None)
            self.head = nn.Conv1d(cfg.width, n_classes, 1)

        def forward(self, x):  # (B, C_in, T) -> (B, n_classes, T)
            h = self.inp(self.in_drop(x))
            for layer in self.layers:
                h = layer(h)
            if self.attn is not None:
                h = self.attn(h.transpose(1, 2)).transpose(1, 2)
            return self.head(h)

    class CausalMSTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.stages = nn.ModuleList(
                [Stage(in_dim, cfg.layers, cfg.attn_window, True)]
                + [Stage(n_classes, cfg.refine_layers, 0, False) for _ in range(cfg.stages - 1)])
            self.register_buffer("mu", torch.zeros(in_dim))
            self.register_buffer("sd", torch.ones(in_dim))

        def forward(self, x):  # (B, T, D) L2-normalised features
            h = ((x - self.mu) / self.sd).transpose(1, 2)
            outs = []
            for i, st in enumerate(self.stages):
                h = st(h if i == 0 else F.softmax(h, dim=1))
                outs.append(h.transpose(1, 2))
            return outs

    return CausalMSTCN()


def _class_weights(Y: list[np.ndarray], n_classes: int) -> np.ndarray:
    """Balanced weights (n / (k * count)) over labelled frames, like sklearn's."""
    y = np.concatenate([v[v >= 0] for v in Y])
    cnt = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(cnt > 0, len(y) / (np.count_nonzero(cnt) * np.maximum(cnt, 1)), 0.0)
    return w.astype(np.float32)


def train_model(cfg: TemporalConfig, labels: list[int], E: list[np.ndarray], Y: list[np.ndarray],
                epochs: int = 300, lr: float = 1e-3, weight_decay: float = 1e-3,
                smooth_weight: float = 0.15, smooth_tau: float = 4.0, balanced: bool = True,
                crop: int = 0, device: str | None = None, seed: int = 0,
                checkpoints: list[int] | None = None, eval_fn=None, verbose: bool = False):
    """Train on whole videos (one padded batch per step).

    E[i]: (n_i, d) raw features; Y[i]: (n_i,) label ids, -1 = ignore. Labels not in
    `labels` are ignored too. `crop` > 0 trains on random crops of that many frames
    (a crop starting mid video sees zero padding where real history would be, so
    it doubles as robustness to sessions that start late).
    If `checkpoints` and `eval_fn(model) -> float` are given, returns
    (model, {epoch: eval_fn(model)}); otherwise the model.
    """
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    col = {lab: i for i, lab in enumerate(labels)}
    X = [_l2n(e) for e in E]
    T = [np.array([col.get(int(v), -1) for v in y], dtype=np.int64) for y in Y]
    n = [min(len(x), len(t)) for x, t in zip(X, T)]
    X, T = [x[:k] for x, k in zip(X, n)], [t[:k] for t, k in zip(T, n)]
    model = build_model(cfg, X[0].shape[1], len(labels)).to(device)
    allx = np.concatenate(X)
    model.mu.copy_(torch.from_numpy(allx.mean(0)))
    model.sd.copy_(torch.from_numpy(allx.std(0) + 1e-4))
    w = torch.from_numpy(_class_weights(T, len(labels)) if balanced
                         else np.ones(len(labels), np.float32)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def batch():
        xs, ts = X, T
        if crop > 0:
            xs, ts = [], []
            for x, t in zip(X, T):
                if len(x) > crop:
                    s = int(rng.integers(0, len(x) - crop + 1))
                    x, t = x[s:s + crop], t[s:s + crop]
                xs.append(x)
                ts.append(t)
        L = max(len(x) for x in xs)
        xb = np.zeros((len(xs), L, xs[0].shape[1]), np.float32)
        tb = np.full((len(xs), L), -1, np.int64)
        for i, (x, t) in enumerate(zip(xs, ts)):
            xb[i, :len(x)], tb[i, :len(t)] = x, t
        return torch.from_numpy(xb).to(device), torch.from_numpy(tb).to(device)

    xb, tb = batch()
    history = {}
    cps = set(checkpoints or [])
    for ep in range(1, epochs + 1):
        model.train()
        if crop > 0:
            xb, tb = batch()
        outs = model(xb)
        loss = 0.0
        valid = tb >= 0
        pair = valid[:, 1:] & valid[:, :-1]
        for out in outs:
            loss = loss + F.cross_entropy(out.reshape(-1, out.shape[-1]), tb.reshape(-1),
                                          weight=w, ignore_index=-1)
            if smooth_weight > 0 and pair.any():
                lp = F.log_softmax(out, dim=-1)
                d = (lp[:, 1:] - lp[:, :-1].detach()).pow(2).clamp(max=smooth_tau ** 2).mean(-1)
                loss = loss + smooth_weight * d[pair].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and ep % 50 == 0:
            print(f"  epoch {ep} loss {float(loss):.3f}")
        if ep in cps and eval_fn is not None:
            model.eval()
            history[ep] = eval_fn(model)
    model.eval()
    model.cpu()
    return (model, history) if checkpoints and eval_fn is not None else model


def predict(model, embs: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Offline: probabilities of the last stage for every frame of one video, (n, n_classes)."""
    import torch

    device = device or "cpu"
    model = model.to(device).eval()
    with torch.no_grad():
        x = torch.from_numpy(_l2n(embs))[None].to(device)
        return torch.softmax(model(x)[-1][0], -1).cpu().numpy()


class TemporalScorer:
    """Scorer protocol wrapper. `probs(emb)` is causal: it only uses embeddings
    passed since the last `reset()`. Label order is `labels` ([0, *graph.ids])."""

    def __init__(self, labels: list[int], model, cfg: TemporalConfig, meta: dict | None = None):
        self.labels = list(labels)
        self.model = model.cpu().eval()
        self.cfg = cfg
        self.meta = dict(meta or {})
        self.horizon = cfg.receptive_field()
        self._buf: deque[np.ndarray] = deque(maxlen=self.horizon)

    def reset(self) -> None:
        self._buf.clear()

    def probs(self, emb: np.ndarray) -> np.ndarray:
        import torch

        self._buf.append(_l2n(emb))
        with torch.no_grad():
            x = torch.from_numpy(np.stack(self._buf))[None]
            p = torch.softmax(self.model(x)[-1][0, -1], -1).numpy()
        return p.astype(np.float64)

    def probs_batch(self, embs: np.ndarray) -> np.ndarray:
        """Offline: all frames of one video at once (same result as probs per frame)."""
        return predict(self.model, embs).astype(np.float64)

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        return None

    # -------- build and io --------
    @classmethod
    def fit(cls, labels: list[int], embs_per_video: list[np.ndarray],
            labels_per_video: list[np.ndarray], cfg: TemporalConfig | None = None,
            **train_kw) -> "TemporalScorer":
        cfg = cfg or TemporalConfig()
        model = train_model(cfg, labels, embs_per_video, labels_per_video, **train_kw)
        return cls(labels, model, cfg, {"train": {k: v for k, v in train_kw.items()
                                                  if isinstance(v, (int, float, str, bool))}})

    def save(self, path: str | Path) -> None:
        import torch

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        in_dim = self.model.mu.shape[0]
        torch.save({"labels": self.labels, "cfg": asdict(self.cfg), "in_dim": in_dim,
                    "state": self.model.state_dict(), "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | Path) -> "TemporalScorer":
        import torch

        d = torch.load(path, map_location="cpu", weights_only=False)
        cfg = TemporalConfig(**d["cfg"])
        model = build_model(cfg, d["in_dim"], len(d["labels"]))
        model.load_state_dict(d["state"])
        return cls(d["labels"], model, cfg, d.get("meta"))
