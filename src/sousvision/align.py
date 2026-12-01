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


class OnlineSegmenter:
    """Cuts a stream of decided step labels into activity segments. A different
    label only opens a new segment once it has lasted `min_len` frames; shorter
    runs stay in the current segment. Offline (`segments`) and live
    (`AlignMonitor`) both use this class, so they cut identically."""

    def __init__(self, min_len: int):
        self.min_len = max(1, int(min_len))
        self.label: int | None = None
        self.start = 0
        self.pending: tuple[int, int, int] | None = None  # label, first frame, count
        self.i = 0

    def push(self, label: int) -> tuple[int, int, int] | None:
        """Add frame i's label. Returns the closed segment (label, start, end) when
        this frame confirms a new one, else None."""
        label, i = int(label), self.i
        self.i += 1
        if self.label is None:
            self.label, self.start = label, i
            return None
        if label == self.label:
            self.pending = None
            return None
        if self.pending is not None and self.pending[0] == label:
            self.pending = (label, self.pending[1], self.pending[2] + 1)
        else:
            self.pending = (label, i, 1)
        if self.pending[2] >= self.min_len:
            closed = (self.label, self.start, self.pending[1])
            self.label, self.start, self.pending = label, self.pending[1], None
            return closed
        return None

    def close(self) -> tuple[int, int, int] | None:
        """End of stream: the open segment, with any short pending run absorbed."""
        if self.label is None:
            return None
        return (self.label, self.start, self.i)


def segments(steps: np.ndarray, min_len: int) -> list[tuple[int, int, int]]:
    """Segments (label, start, end) of a decoded label sequence (see OnlineSegmenter)."""
    seg = OnlineSegmenter(min_len)
    out = [c for c in (seg.push(x) for x in np.asarray(steps)) if c is not None]
    last = seg.close()
    return out + ([last] if last else [])


def segment_scores(dec: dict, probs: np.ndarray, labels: list[int], dur: DurationModel,
                   cfg: SegmentConfig, fps: float = 1.0) -> list[dict]:
    """One record per segment: frames [start, end), the step the graph expects
    (the segment's decoded label), the three cues, the final score and the
    running score per frame (cues over the frames seen so far; before the segment
    ends only an overlong duration counts), which `flag_segments` uses for alert
    times."""
    col = {lab: i for i, lab in enumerate(labels)}
    out = []
    for step, s, e in segments(dec["steps"], cfg.min_len):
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


# ---------------------------------------------------------------- live monitor
class AlignMonitor:
    """Live use: feed the recogniser's probabilities once per tick. Frames are
    decided `lag` ticks late (exactly as `decode` does), cut into segments by
    `OnlineSegmenter`, and one anomaly event is raised per segment: as soon as
    the score over its confirmed frames reaches the threshold (only an overlong
    duration counts while it is open), or when it closes with a final score
    (which also counts a too short duration) at or above it. Closed segments get
    the same final scores as `segment_scores` on the offline decode.

    The bundle (see `fit_bundle`) holds the decoder and segment settings, the
    threshold and the normal step durations. It is calibrated for one recogniser,
    so it is stored next to that recogniser's file as `<classifier>.align.json`."""

    def __init__(self, graph: StepGraph, bundle: dict):
        self.graph = graph
        self.bundle = bundle
        self.align_cfg = AlignConfig(**bundle["align"])
        self.seg_cfg = SegmentConfig(**bundle["segment"])
        self.threshold = float(bundle["threshold"])
        self.fps = float(bundle.get("fps", 1.0))
        self.dur = DurationModel({int(k): v for k, v in bundle["durations"]["mu"].items()},
                                 {int(k): v for k, v in bundle["durations"]["sd"].items()})
        self.ag = AlignGraph(graph, self.align_cfg)
        self.labels = self.ag.labels
        if bundle.get("labels") and list(bundle["labels"]) != self.labels:
            raise ValueError("aligner bundle labels do not match the recipe graph")
        self.reset()

    @classmethod
    def load(cls, path, graph: StepGraph) -> "AlignMonitor":
        import json
        from pathlib import Path
        return cls(graph, json.loads(Path(path).read_text()))

    def reset(self) -> None:
        self.al = OnlineAligner(self.ag)
        self.seg = OnlineSegmenter(self.seg_cfg.min_len)
        self.probs: list[np.ndarray] = []
        self.times: list[float] = []
        self.flags: list[bool] = []
        self.steps: list[int] = []
        self.closed: list[dict] = []   # {step, start, end, score, alerted}
        self._alerted = False

    # -------- scoring --------
    def _cues(self, step: int, s: int, e: int) -> tuple[float, float, float]:
        n = e - s
        if n <= 0:
            return 0.0, 0.0, 0.0
        col = self.labels.index(step)
        miss = 1 - float(np.mean([self.probs[k][col] for k in range(s, e)]))
        drop = float(np.mean(self.flags[s:e]))
        z = self.dur.z(step, n / self.fps) if step else 0.0
        return miss, drop, z

    def _score(self, step: int, s: int, e: int, final: bool) -> float:
        miss, drop, z = self._cues(step, s, e)
        c = self.seg_cfg
        return c.w_miss * miss + c.w_drop * drop + c.w_dur * (abs(z) if final else max(0.0, z))

    def _event(self, step: int, s: int, e: int, t: float, final: bool):
        from .tracker import Event, EventType
        miss, drop, z = self._cues(step, s, e)
        c = self.seg_cfg
        parts = {"look": c.w_miss * miss, "fit": c.w_drop * drop,
                 "time": c.w_dur * (abs(z) if final else max(0.0, z))}
        why = max(parts, key=parts.get)
        name = self.graph.step(step).name if step else ""
        if not step:
            msg = "Something unexpected is happening between steps."
        elif why == "time":
            msg = f"{name} is taking much longer than usual." if z > 0 else f"{name} was much shorter than usual."
        elif why == "fit":
            msg = f"What is happening now does not fit the recipe at {name}."
        else:
            msg = f"{name} does not look like it usually does."
        return Event(EventType.ANOMALY, t, step or None, message=msg)

    def _close(self, seg: tuple[int, int, int], t: float) -> list:
        step, s, e = seg
        score = self._score(step, s, e, final=True)
        events = []
        if not self._alerted and score >= self.threshold:
            events.append(self._event(step, s, e, t, final=True))
        self.closed.append({"step": step, "start": s, "end": e, "score": score,
                            "alerted": self._alerted or bool(events)})
        self._alerted = False
        return events

    def _decided(self, state: int, err: bool) -> list:
        self.flags.append(bool(err))
        self.steps.append(int(self.ag.step_of[state]))
        t = self.times[-1]
        closed = self.seg.push(self.steps[-1])
        events = self._close(closed, t) if closed is not None else []
        # open segment, confirmed frames only (a pending run may still split off)
        end = self.seg.pending[1] if self.seg.pending is not None else self.seg.i
        if not self._alerted and self._score(self.seg.label, self.seg.start, end, final=False) >= self.threshold:
            events.append(self._event(self.seg.label, self.seg.start, end, t, final=False))
            self._alerted = True
        return events

    # -------- api --------
    def update(self, t: float, probs: np.ndarray) -> list:
        """One tick. Returns anomaly events (tracker.Event), usually none."""
        p = np.asarray(probs, float)
        self.probs.append(p)
        self.times.append(float(t))
        self.al.step(self.ag.emissions(p[None])[0])
        if len(self.probs) - 1 < self.align_cfg.lag:
            return []
        s, err = self.al.backtrack(self.align_cfg.lag)
        return self._decided(s, err)

    def finalize(self, t: float | None = None) -> list:
        """End of session: decide the last `lag` frames and close the open segment."""
        n = len(self.probs)
        if n == 0:
            return []
        events = []
        for i in range(len(self.flags), n):
            s, err = self.al.backtrack(n - 1 - i)
            events += self._decided(s, err)
        last = self.seg.close()
        if last is not None:
            events += self._close(last, self.times[-1] if t is None else t)
        return events

    def state(self) -> dict:
        if self.seg.label is None:
            return {"step": None, "score": 0.0, "threshold": round(self.threshold, 3)}
        end = self.seg.pending[1] if self.seg.pending is not None else self.seg.i
        return {"step": self.seg.label,
                "score": round(self._score(self.seg.label, self.seg.start, end, final=False), 3),
                "threshold": round(self.threshold, 3)}


def fit_bundle(graph: StepGraph, normal_probs: list[np.ndarray], normal_labels: list[np.ndarray],
               align_cfg: AlignConfig, seg_cfg: SegmentConfig, quantile: float,
               fold_of: list[int] | None = None, fps: float = 1.0) -> dict:
    """Calibrate on normal videos only. normal_probs: held out (out of fold)
    recogniser probabilities per video; normal_labels: ground truth step labels
    per frame. When fold_of is given, the durations used to score a video come
    from the other folds. Threshold = quantile of the held out segment scores."""
    ag = AlignGraph(graph, align_cfg)
    fold_of = list(fold_of) if fold_of is not None else [0] * len(normal_probs)
    scores = []
    for k in sorted(set(fold_of)):
        others = [y for y, f in zip(normal_labels, fold_of) if f != k] or normal_labels
        dur = DurationModel.fit(others, fps)
        for p, f in zip(normal_probs, fold_of):
            if f == k:
                scores += [s["score"] for s in segment_scores(decode(ag, p), p, ag.labels, dur, seg_cfg, fps)]
    dur = DurationModel.fit(normal_labels, fps)
    return {"align": align_cfg.to_dict(), "segment": seg_cfg.to_dict(), "quantile": quantile,
            "threshold": float(np.quantile(scores, quantile)), "fps": fps, "labels": ag.labels,
            "durations": {"mu": {str(k): v for k, v in dur.mu.items()},
                          "sd": {str(k): v for k, v in dur.sd.items()}},
            "n_normal_videos": len(normal_probs), "n_normal_segments": len(scores)}
