"""Causal within-step mistake detector from error description text features.

The graph tracker catches skips and repeats; modifications, slips, corrections
and additions keep the step order, so they need a per frame signal. GTG2Vid
(Lee & Elhamifar, ICCV 2025) ships, for every EgoPER step, a VideoCLIP text
feature of the step description ("normal type") and of several GPT-4o mini
descriptions per error type (type 1 modification, 2 slip, 3 correction, and
type 4 additions that belong to no step, filed as action -1). Its Error
Recognition Module scores a frame x against step y and error type m with

    s(x, y, m) = sigmoid((t_{y,0} ⊙ t_{y,m})ᵀ x)

and takes the argmax type for frames its graph alignment has already flagged.
That module only recognises the type; GTG2Vid detects error frames by dropping
them in the task graph alignment, which is offline. This module is our own
reimplementation of the idea (the GTG2Vid repo ships no license, no code was
read), used as a causal detector:

* the frame feature is the mean of the last `window` frames (current and past);
* the step is the recogniser's guess (a `ClassifierScorer` on the same features),
  or the ground truth for an upper bound;
* the raw score of a frame for step k is the max over that step's error
  descriptions (and the additions) of one of the VARIANTS below;
* the raw score is turned into an anomaly in [0, 1] with a per step calibration
  from held out normal frames: anomaly = sigmoid(slope * (raw - cal_k) / sd_k),
  so 0.5 means "as unusual as quantile q of normal frames for that step" and the
  tracker's ANOMALY alert (3 s mean >= 0.8) sits a fixed margin above it.

`ErrorTextScorer` follows the Scorer protocol (`labels`, `probs`, `anomaly`,
`reset`), so `egoper.evaluate` and the tracker use it unchanged. It also predicts
the most likely error type per frame and keeps a per video log for evaluation.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .scorer import l2n

TYPE_NAMES = {1: "Modification", 2: "Slip", 3: "Correction", 4: "Addition"}
ADDITION = 4

# raw score variants; every one is "higher = more like an error of step k"
VARIANTS = ("joint_max", "joint_mean", "diff_max", "diff_mean", "err_max", "normal")

_ERR_RE = re.compile(r"action_(-?\d+)_type_(\d+)_(\d+)\.npy$", re.IGNORECASE)
_NORMAL_RE = re.compile(r"action_(\d+)\.npy$", re.IGNORECASE)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class ErrorTextBank:
    """Text features. normal[k]: (d,); errors[k][m]: (n, d) for m in 1..3;
    additions: (n, d) type 4 descriptions shared by all steps."""
    normal: dict[int, np.ndarray]
    errors: dict[int, dict[int, np.ndarray]]
    additions: np.ndarray | None = None

    @classmethod
    def load(cls, normal_dir: str | Path, error_dir: str | Path) -> "ErrorTextBank":
        normal = {}
        for f in Path(normal_dir).glob("*.npy"):
            m = _NORMAL_RE.search(f.name)
            if m:
                normal[int(m.group(1))] = l2n(np.load(f).astype(np.float32).reshape(-1))
        errs: dict[int, dict[int, list]] = {}
        adds = []
        for f in sorted(Path(error_dir).glob("*.npy")):
            m = _ERR_RE.search(f.name)
            if not m:
                continue
            step, typ = int(m.group(1)), int(m.group(2))
            v = l2n(np.load(f).astype(np.float32).reshape(-1))
            if step < 0 or typ == ADDITION:
                adds.append(v)
            else:
                errs.setdefault(step, {}).setdefault(typ, []).append(v)
        errors = {k: {t: np.stack(v) for t, v in d.items()} for k, d in errs.items()}
        return cls(normal, errors, np.stack(adds) if adds else None)

    def descriptions(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """(D, types): all error descriptions for `step` plus the additions."""
        mats, types = [], []
        for t, d in sorted(self.errors.get(step, {}).items()):
            mats.append(d)
            types += [t] * len(d)
        if self.additions is not None:
            mats.append(self.additions)
            types += [ADDITION] * len(self.additions)
        if not mats:
            return np.zeros((0, len(next(iter(self.normal.values()))))), np.zeros(0, int)
        return np.concatenate(mats), np.array(types)


class _StepScorer:
    """Precomputed matrices for one step; scores many frames at once."""

    def __init__(self, bank: ErrorTextBank, step: int):
        self.normal = bank.normal[step]
        self.D, self.types = bank.descriptions(step)
        self.type_ids = sorted(set(self.types.tolist()))
        self.joint = self.normal[None] * self.D                       # (n, d)
        self.joint_mean = np.stack([self.normal * self.D[self.types == t].mean(0)
                                    for t in self.type_ids]) if len(self.D) else self.joint

    def type_scores(self, x: np.ndarray, variant: str) -> np.ndarray:
        """x: (T, d) unit frames -> (T, n_types) per type score, columns `type_ids`."""
        x = np.asarray(x, np.float64)  # the joint score sits within ~0.01 of 0.5
        if variant == "joint_mean":
            return _sigmoid(x @ self.joint_mean.T)
        if variant == "joint_max":
            per = _sigmoid(x @ self.joint.T)
        else:
            per = x @ self.D.T
            if variant == "diff_mean":
                return np.stack([per[:, self.types == t].mean(1) for t in self.type_ids], 1) \
                    - (x @ self.normal)[:, None]
            if variant in ("diff_max", "normal"):
                per = per - (x @ self.normal)[:, None]
        return np.stack([per[:, self.types == t].max(1) for t in self.type_ids], 1)

    def raw(self, x: np.ndarray, variant: str) -> tuple[np.ndarray, np.ndarray]:
        """(T,) raw error score and (T,) most likely error type."""
        ts = self.type_scores(x, variant)
        typ = np.array(self.type_ids)[ts.argmax(1)]
        if variant == "normal":  # control: ignore the error text, only "unlike the step"
            return -(np.asarray(x, np.float64) @ self.normal), typ
        return ts.max(1), typ


def pool_causal(x: np.ndarray, window: int) -> np.ndarray:
    """Row t = unit mean of unit rows t - window + 1 .. t (never looks ahead)."""
    x = l2n(np.asarray(x, np.float32))
    if window <= 1:
        return x
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1]), np.float32), x]), 0)
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(i - window, 0)
    return l2n((c[i] - c[lo]) / (i - lo)[:, None])


@dataclass
class Calibration:
    """Per step reference from held out normal frames: anomaly =
    sigmoid(slope * (raw - cal[k]) / sd[k]); steps without data use the pooled values."""
    cal: dict[int, float] = field(default_factory=dict)
    sd: dict[int, float] = field(default_factory=dict)
    slope: float = 1.0
    pooled_cal: float = 0.0
    pooled_sd: float = 1.0

    def anomaly(self, raw, step: int):
        c = self.cal.get(step, self.pooled_cal)
        s = max(self.sd.get(step, self.pooled_sd), 1e-6)
        return _sigmoid(self.slope * (np.asarray(raw, float) - c) / s)

    def anomaly_frames(self, raw: np.ndarray, steps: np.ndarray) -> np.ndarray:
        """Vectorised: per frame anomaly under per frame steps; NaN on background or NaN raw."""
        steps = np.asarray(steps)
        c = np.array([self.cal.get(int(k), self.pooled_cal) for k in steps], float)
        s = np.maximum([self.sd.get(int(k), self.pooled_sd) for k in steps], 1e-6)
        out = _sigmoid(self.slope * (np.asarray(raw, float) - c) / s)
        out[(steps <= 0) | ~np.isfinite(raw)] = np.nan
        return out

    @classmethod
    def fit(cls, raw: np.ndarray, steps: np.ndarray, quantile: float, slope: float,
            min_frames: int = 30) -> "Calibration":
        """raw, steps: held out normal frames (step guess, 0 = background, skipped)."""
        ok = (steps > 0) & np.isfinite(raw)
        r, s = raw[ok], steps[ok]
        pooled_cal, pooled_sd = float(np.quantile(r, quantile)), float(r.std() + 1e-9)
        cal, sd = {}, {}
        for k in np.unique(s):
            rk = r[s == k]
            if len(rk) >= min_frames:
                cal[int(k)] = float(np.quantile(rk, quantile))
                sd[int(k)] = float(rk.std() + 1e-9)
        return cls(cal, sd, slope, pooled_cal, pooled_sd)

    def to_dict(self) -> dict:
        return {"cal": {str(k): v for k, v in self.cal.items()},
                "sd": {str(k): v for k, v in self.sd.items()}, "slope": self.slope,
                "pooled_cal": self.pooled_cal, "pooled_sd": self.pooled_sd}


class ErrorTextDetector:
    """Raw scores and type guesses for frames under a given step (no state)."""

    def __init__(self, bank: ErrorTextBank, variant: str = "joint_max", window: int = 3):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.bank, self.variant, self.window = bank, variant, window
        self._steps = {k: _StepScorer(bank, k) for k in bank.normal}

    @property
    def steps(self) -> list[int]:
        return sorted(self._steps)

    def score_pooled(self, x: np.ndarray, step: int) -> tuple[float, int]:
        """One pooled unit frame (d,) under `step` -> (raw, type)."""
        r, t = self._steps[step].raw(x[None], self.variant)
        return float(r[0]), int(t[0])

    def score_video(self, embs: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Offline: (T, d) frames and (T,) step per frame -> raw (NaN where the step has
        no text, e.g. background) and type (0 there). Same as the live path."""
        x = pool_causal(embs, self.window)
        raw = np.full(len(x), np.nan)
        typ = np.zeros(len(x), int)
        for k in np.unique(steps):
            if int(k) not in self._steps:
                continue
            m = steps == k
            raw[m], typ[m] = self._steps[int(k)].raw(x[m], self.variant)
        return raw, typ


class ErrorTextScorer:
    """Scorer wrapper: step probabilities from `step_scorer`, anomaly from error text.

    `probs` pushes the frame into the pooling buffer (call it once per tick, before
    `anomaly`, as `SousVision.process_embedding` does). Every tick logs the most
    likely error type under the best non background step and the anomaly under
    the step the pipeline asked about (None when it did not ask). `reset` starts a
    new per video log in `history`.
    """

    def __init__(self, step_scorer, detector: ErrorTextDetector, calibration: Calibration):
        self.step = step_scorer
        self.labels = list(step_scorer.labels)
        self.det = detector
        self.calib = calibration
        self._buf: deque[np.ndarray] = deque(maxlen=max(detector.window, 1))
        self._x: np.ndarray | None = None
        self.history: list[dict[str, list]] = []

    def reset(self) -> None:
        if hasattr(self.step, "reset"):
            self.step.reset()
        self._buf.clear()
        self._x = None
        self.history.append({"type": [], "anomaly": [], "type_step": []})

    def _log(self) -> dict[str, list]:
        if not self.history:
            self.history.append({"type": [], "anomaly": [], "type_step": []})
        return self.history[-1]

    def probs(self, emb: np.ndarray) -> np.ndarray:
        e = np.asarray(emb, np.float32)
        p = self.step.probs(e)
        self._buf.append(l2n(e[: self.feature_dim]))
        self._x = l2n(np.mean(self._buf, axis=0))
        # type guess under the most likely non background step, for every tick
        order = [self.labels[i] for i in np.argsort(-np.asarray(p))]
        k = next((lab for lab in order if lab in self.det._steps), None)
        log = self._log()
        log["type"].append(self.det.score_pooled(self._x, k)[1] if k is not None else 0)
        log["type_step"].append(k or 0)
        log["anomaly"].append(None)
        return p

    @property
    def feature_dim(self) -> int:
        return len(next(iter(self.det.bank.normal.values())))

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        if self._x is None or label not in self.det._steps:
            return None
        raw, typ = self.det.score_pooled(self._x, label)
        a = float(self.calib.anomaly(raw, label))
        log = self._log()
        if log["anomaly"]:
            log["anomaly"][-1] = a
            log["type"][-1] = typ
            log["type_step"][-1] = label
        return a


class OracleStepScorer:
    """Ground truth steps for the upper bound: each 'embedding' is the frame feature
    (first `dim` values) followed by a one hot row over `labels`."""

    def __init__(self, labels: list[int], dim: int):
        self.labels = list(labels)
        self.dim = dim

    def probs(self, emb: np.ndarray) -> np.ndarray:
        return np.asarray(emb[self.dim:], float)

    def anomaly(self, emb, label):  # pragma: no cover - wrapped
        return None


def with_one_hot(embs: np.ndarray, steps: np.ndarray, labels: list[int]) -> np.ndarray:
    """Frames plus a one hot of the ground truth step (unknown ids, e.g. -1, go to 0)."""
    col = {lab: i for i, lab in enumerate(labels)}
    oh = np.zeros((len(embs), len(labels)), np.float32)
    n = min(len(embs), len(steps))
    oh[np.arange(n), [col.get(int(s), 0) for s in steps[:n]]] = 1
    oh[n:, 0] = 1
    return np.hstack([np.asarray(embs, np.float32), oh])


# -------- error type recognition (GTG2Vid's ER metrics, as described in the paper) --------

def causal_max_filter(types: np.ndarray, flagged: np.ndarray, window: int = 3) -> np.ndarray:
    """Per frame type among flagged frames, smoothed causally: the most frequent
    type among the flagged frames of the last `window` ticks (ties: latest)."""
    out = np.zeros(len(types), int)
    for t in np.flatnonzero(flagged):
        lo = max(0, t - window + 1)
        recent = [int(types[i]) for i in range(lo, t + 1) if flagged[i] and types[i] > 0]
        if recent:
            vals, counts = np.unique(recent, return_counts=True)
            best = vals[counts == counts.max()]
            out[t] = next(x for x in reversed(recent) if x in best)
    return out


def er_metrics(gt_types: list[np.ndarray], pred_types: list[np.ndarray],
               type_ids: list[int] | None = None) -> dict:
    """GTG2Vid's ER metrics. F1@0 per error type (a predicted segment of type m is a
    true positive if it overlaps a not yet matched ground truth segment of type m);
    EAcc = share of error types with F1@0 > 0; w-F1@0 = EAcc * mean F1@0 over types.
    Types are those present in the ground truth unless given."""
    from .egoper.metrics import segmental_counts

    if type_ids is None:
        type_ids = sorted({int(t) for g in gt_types for t in np.unique(g) if t > 0})
    per = {}
    for m in type_ids:
        tp = fp = fn = 0
        for g, p in zip(gt_types, pred_types):
            a, b, c = segmental_counts(np.asarray(g), np.asarray(p)[: len(g)], m, overlap=1e-9)
            tp, fp, fn = tp + a, fp + b, fn + c
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        per[TYPE_NAMES.get(m, str(m))] = {"F1@0": f1, "tp": tp, "fp": fp, "fn": fn}
    f1s = [v["F1@0"] for v in per.values()]
    eacc = float(np.mean([f > 0 for f in f1s])) if f1s else float("nan")
    return {"EAcc": eacc, "w-F1@0": eacc * float(np.mean(f1s)) if f1s else float("nan"),
            "mean_F1@0": float(np.mean(f1s)) if f1s else float("nan"), "per_type": per}


def segment_type_accuracy(gt_types: list[np.ndarray], frame_types: list[np.ndarray]) -> dict:
    """Recognition given perfect detection: majority frame type inside each ground
    truth error segment vs its type. Returns overall and per type accuracy."""
    from .egoper.metrics import label_runs

    hit, tot = {}, {}
    for g, p in zip(gt_types, frame_types):
        for lab, s, e in label_runs(np.asarray(g)):
            if lab <= 0:
                continue
            seg = np.asarray(p)[s:e]
            seg = seg[seg > 0]
            pred = int(np.bincount(seg).argmax()) if len(seg) else 0
            name = TYPE_NAMES.get(int(lab), str(lab))
            tot[name] = tot.get(name, 0) + 1
            hit[name] = hit.get(name, 0) + int(pred == lab)
    n = sum(tot.values())
    return {"accuracy": sum(hit.values()) / n if n else float("nan"), "n_segments": n,
            "per_type": {k: {"correct": hit[k], "total": tot[k], "rate": hit[k] / tot[k]}
                         for k in sorted(tot)}}
