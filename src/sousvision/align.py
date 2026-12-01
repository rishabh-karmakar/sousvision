"""Causal graph alignment with an error ("drop") state.

GTG2Vid (Lee & Elhamifar, ICCV 2025) gets its error detection from aligning the
whole video to a task graph while allowing frames to be dropped: a frame that no
step allowed by the graph explains well enough is matched to nothing, and those
frames are its errors. This module does the same idea online, with our own
formulation (no GTG2Vid code is used):

* hidden state = (D, c, e): D the set of steps finished so far (closed under
  predecessors), c the current activity (0 = background, or a step whose
  predecessors are all in D), e = 0 normal / 1 error;
* normal frames are scored by the step recogniser, log p(c | x_t);
* error frames get a constant score log(theta): an error frame is one where
  every step the graph allows is less likely than theta;
* moving to a new step costs `switch`; reaching a step whose predecessors are not
  finished additionally costs `skip` per missing predecessor (they count as
  omitted); entering / leaving the error state costs `enter` / `leave`;
* a finished step cannot be entered again, so repeats and out of order steps can
  only be explained by the error state or by paying for skips.

Decoding is max-product (Viterbi) run forward one frame at a time. With `lag`
L, frame t is decided at time t + L by backtracking from the best state, so the
output is causal with an L second delay (L = 0: decide on arrival). `decode`
gives the same result as calling `OnlineAligner.step` frame by frame.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .graph import StepGraph

NEG = -1e18


@dataclass
class AlignConfig:
    theta: float = 0.05      # error frame likelihood; lower = fewer error frames
    switch: float = 2.0      # cost of starting a new activity
    skip: float = 4.0        # extra cost per skipped (unfinished) predecessor
    enter: float = 2.0       # cost of entering the error state
    leave: float = 0.0       # cost of leaving it
    lag: int = 0             # decision delay in frames
    floor: float = 1e-4      # probability floor before the log

    def to_dict(self) -> dict:
        return asdict(self)


class AlignGraph:
    """State space and transition costs for one step graph."""

    def __init__(self, graph: StepGraph, cfg: AlignConfig):
        self.graph = graph
        self.cfg = cfg
        ids = list(graph.ids)
        self.labels = [0] + ids
        col = {lab: i for i, lab in enumerate(self.labels)}
        anc = {s: graph.ancestors(s) for s in ids}
        pred = {s: graph.predecessors(s) for s in ids}

        # downsets (closed under predecessors), breadth first from the empty set
        downs, queue = [frozenset()], [frozenset()]
        seen = {frozenset()}
        while queue:
            d = queue.pop(0)
            for s in ids:
                if s not in d and pred[s] <= d:
                    nd = d | {s}
                    if nd not in seen:
                        seen.add(nd)
                        downs.append(nd)
                        queue.append(nd)
        states = []
        for d in downs:
            states.append((d, 0))
            states += [(d, s) for s in ids if s not in d and anc[s] <= d]
        self.states = states
        self.index = {st: i for i, st in enumerate(states)}
        self.emit_col = np.array([col[c] for _, c in states])
        self.step_of = np.array([c for _, c in states])
        S = len(states)

        # A[i, j]: log score of moving from state i to state j (NEG = not allowed)
        A = np.full((S, S), NEG)
        for i, (d, c) in enumerate(states):
            A[i, i] = 0.0
            done = d | ({c} if c else frozenset())
            # finish the current step, then background
            if c:
                j = self.index.get((done, 0))
                if j is not None:
                    A[i, j] = max(A[i, j], -cfg.switch)
            # start any step not finished yet; its unfinished ancestors are skipped
            for s in ids:
                if s in done:
                    continue
                missing = anc[s] - done
                j = self.index.get((done | anc[s], s))
                if j is None:
                    continue
                A[i, j] = max(A[i, j], -cfg.switch - cfg.skip * len(missing))
        self.A = A
        self.start = np.full(S, NEG)
        self.start[self.index[(frozenset(), 0)]] = 0.0
        for s in ids:  # may also start directly in a first step
            if not anc[s]:
                self.start[self.index[(frozenset(), s)]] = -cfg.switch

    def emissions(self, probs: np.ndarray) -> np.ndarray:
        """(n, S) log scores of normal frames from (n, 1 + K) recogniser probs."""
        lp = np.log(np.maximum(np.asarray(probs, float), self.cfg.floor))
        return lp[:, self.emit_col]


class OnlineAligner:
    """Frame by frame forward Viterbi with an error state and fixed lag decisions."""

    def __init__(self, ag: AlignGraph):
        self.ag = ag
        self.cfg = ag.cfg
        self.reset()

    def reset(self) -> None:
        self.v = None                 # best log score per normal state
        self.u = None                 # best log score per error state
        self.bp_v: list[np.ndarray] = []   # back pointers into [v states | u states]
        self.bp_u: list[np.ndarray] = []
        self.t = 0

    def step(self, emis_row: np.ndarray) -> None:
        cfg, A = self.cfg, self.ag.A
        S = len(emis_row)
        log_theta = np.log(cfg.theta)
        if self.v is None:
            self.v = self.ag.start + emis_row
            self.u = self.ag.start - cfg.enter + log_theta
            self.bp_v.append(np.full(S, -1, np.int32))
            self.bp_u.append(np.full(S, -1, np.int32))
        else:
            # source of a normal frame: a normal state or an error state left at cost `leave`
            cand = np.concatenate([self.v[:, None] + A, (self.u - cfg.leave)[:, None] + A], 0)
            arg = cand.argmax(0)
            v_new = cand[arg, np.arange(S)] + emis_row
            # error frame: stay in error, or enter it from the same normal state
            stay, enter = self.u, self.v - cfg.enter
            u_from_v = enter > stay
            u_new = np.where(u_from_v, enter, stay) + log_theta
            self.bp_v.append(arg.astype(np.int32))
            self.bp_u.append(np.where(u_from_v, np.arange(S), S + np.arange(S)).astype(np.int32))
            self.v, self.u = v_new, u_new
        self.t += 1

    def best(self) -> tuple[int, bool, float]:
        """(state, is_error, margin) at the current frame; margin = best error minus
        best normal log score (> 0 means the error explanation wins)."""
        bv, bu = int(self.v.argmax()), int(self.u.argmax())
        margin = float(self.u[bu] - self.v[bv])
        return (bu, True, margin) if margin > 0 else (bv, False, margin)

    def backtrack(self, steps: int) -> tuple[int, bool]:
        """State and error flag `steps` frames before the current frame along the
        best path ending now."""
        s, err, _ = self.best()
        node = s + (len(self.v) if err else 0)
        S = len(self.v)
        for k in range(steps):
            t = self.t - 1 - k
            bp = self.bp_u[t][node - S] if node >= S else self.bp_v[t][node]
            node = int(bp)
        return (node - S, True) if node >= S else (node, False)


def decode(ag: AlignGraph, probs: np.ndarray, lag: int | None = None) -> dict:
    """Causal decode of one video. Returns per frame error flags, step labels
    (0 = background) and the error margin at decision time."""
    lag = ag.cfg.lag if lag is None else lag
    emis = ag.emissions(probs)
    n = len(emis)
    al = OnlineAligner(ag)
    flags = np.zeros(n, bool)
    steps = np.zeros(n, int)
    margin = np.zeros(n)
    for t in range(n):
        al.step(emis[t])
        if t >= lag:
            s, err = al.backtrack(lag)
            flags[t - lag], steps[t - lag] = err, ag.step_of[s]
            margin[t - lag] = al.best()[2]
    for k in range(min(lag, n)):  # the last `lag` frames are decided at the end
        t = n - lag + k
        s, err = al.backtrack(n - 1 - t)
        flags[t], steps[t] = err, ag.step_of[s]
        margin[t] = al.best()[2]
    return {"flags": flags, "steps": steps, "margin": margin}


def offline_decode(ag: AlignGraph, probs: np.ndarray) -> dict:
    """Full Viterbi backtrack from the end (non-causal reference)."""
    return decode(ag, probs, lag=len(probs))


# ---------------------------------------------------------------- segment level errors
# EgoPER marks whole step instances as errors (median error segment 12 s on tea),
# so isolated error frames fail error F1 at IoU 0.5. We cut the decoded path into
# activity segments and give each one a score from three cues, each of which
# separates error from normal segments on its own (tea, ground truth segments:
# AUC 0.75, 0.6 to 0.7, 0.6):
#   * miss: 1 - mean recogniser probability of the step the graph expects;
#   * drop: share of the segment's frames the aligner put in the error state;
#   * dur: |z| of log duration against normal instances of that step.
# score = w_miss * miss + w_drop * drop + w_dur * dur. The threshold comes from
# segments of held out normal videos (a quantile), never from error videos.

@dataclass
class SegmentConfig:
    w_miss: float = 1.0
    w_drop: float = 1.0
    w_dur: float = 0.15
    min_len: int = 3          # shorter runs merge into the previous segment

    def to_dict(self) -> dict:
        return asdict(self)


class DurationModel:
    """Log normal step durations (seconds) from normal videos."""

    def __init__(self, mu: dict[int, float], sd: dict[int, float]):
        self.mu, self.sd = mu, sd

    @classmethod
    def fit(cls, label_seqs: list[np.ndarray], fps: float = 1.0, min_sd: float = 0.1) -> "DurationModel":
        d: dict[int, list[float]] = {}
        for y in label_seqs:
            for lab, s, e in _runs(np.asarray(y)):
                if lab > 0:
                    d.setdefault(int(lab), []).append((e - s) / fps)
        mu = {k: float(np.mean(np.log(v))) for k, v in d.items()}
        sd = {k: float(np.std(np.log(v)) + min_sd) for k, v in d.items()}
        return cls(mu, sd)

    def z(self, step: int, seconds: float) -> float:
        if step not in self.mu or seconds <= 0:
            return 0.0
        return (np.log(seconds) - self.mu[step]) / self.sd[step]

    def to_dict(self) -> dict:
        return {"mu": self.mu, "sd": self.sd}


def _runs(x: np.ndarray) -> list[tuple[int, int, int]]:
    if len(x) == 0:
        return []
    cut = np.flatnonzero(x[1:] != x[:-1]) + 1
    s = np.r_[0, cut]
    e = np.r_[cut, len(x)]
    return [(int(x[a]), int(a), int(b)) for a, b in zip(s, e)]


def segments(steps: np.ndarray, min_len: int) -> list[tuple[int, int, int]]:
    """Runs of the decoded step label; runs shorter than min_len join the previous one."""
    out: list[tuple[int, int, int]] = []
    for lab, s, e in _runs(np.asarray(steps)):
        if out and (e - s < min_len or lab == out[-1][0]):
            out[-1] = (out[-1][0], out[-1][1], e)
        else:
            out.append((lab, s, e))
    return out


def segment_scores(dec: dict, probs: np.ndarray, labels: list[int], dur: DurationModel,
                   cfg: SegmentConfig, fps: float = 1.0) -> list[dict]:
    """One record per segment: frames [start, end), the step the graph expects
    (majority of the decoded path), the three cues, the final score and the
    running score per frame (cues over the frames seen so far; before the segment
    ends only an overlong duration counts), which `flag_segments` uses for alert
    times."""
    col = {lab: i for i, lab in enumerate(labels)}
    out = []
    for _, s, e in segments(dec["steps"], cfg.min_len):
        step = int(np.bincount(dec["steps"][s:e]).argmax())
        p = probs[s:e, col[step]]
        drop = dec["flags"][s:e].astype(float)
        k = np.arange(1, e - s + 1)
        miss_run = 1 - np.cumsum(p) / k
        drop_run = np.cumsum(drop) / k
        dur_run = np.array([max(0.0, dur.z(step, kk / fps)) if step else 0.0 for kk in k])
        run = cfg.w_miss * miss_run + cfg.w_drop * drop_run + cfg.w_dur * dur_run
        dz = abs(dur.z(step, (e - s) / fps)) if step else 0.0
        final = cfg.w_miss * miss_run[-1] + cfg.w_drop * drop_run[-1] + cfg.w_dur * dz
        out.append({"start": s, "end": e, "step": step, "miss": float(miss_run[-1]),
                    "drop": float(drop_run[-1]), "dur_z": float(dz), "score": float(final),
                    "running": run})
    return out


def flag_segments(segs: list[dict], n: int, threshold: float, fps: float = 1.0,
                  skip_background: bool = False) -> tuple[np.ndarray, list[float]]:
    """Frame flags (whole segments painted once their final score reaches the
    threshold, like the tracker's frame_predictions) and alert times (seconds):
    the first frame where the running score reaches it, else the segment end."""
    flags = np.zeros(n, bool)
    alerts = []
    for sg in segs:
        if skip_background and sg["step"] == 0:
            continue
        if sg["score"] >= threshold:
            flags[sg["start"]:sg["end"]] = True
            hit = np.flatnonzero(sg["running"] >= threshold)
            t = sg["start"] + (int(hit[0]) if len(hit) else sg["end"] - sg["start"] - 1)
            alerts.append(t / fps)
    return flags, alerts
