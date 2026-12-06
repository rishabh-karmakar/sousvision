"""Online, graph constrained step tracker.

Each tick receives a probability vector over labels [0 (background), *step_ids].
The tracker smooths it, confirms a step change only after it persists for
`min_consecutive` ticks, and checks every newly started step against the recipe
graph:

* started before all of its ancestors           -> SKIPPED alert (ancestors still pending)
* a pending skipped step shows up later          -> OUT_OF_ORDER (it was done late)
* a finished, non repeatable step starts again   -> REPEATED alert
* a skipped step never shows up by the end       -> OMITTED (from finalize)

Recognition is noisy (some steps rarely reach the entry threshold), so before a
skip alert the tracker looks for weaker evidence that the missing steps were done:

* a missing step whose own smoothed probability briefly peaked at or above
  `soft_done_prob` since its last started ancestor counts as done (no alert);
* a skip alert must clear `violation_min_prob` plus `skip_prob_per_step` for each
  extra missing step it names, and one that would name more than `max_skip_alert`
  steps at once is taken as a recognition gap: the steps count as done unseen.

This is the MVP decoder. The planned upgrade is an HMM whose transition prior
favours graph consistent moves (see CLAUDE.md, milestone M3).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path

import numpy as np

from .graph import StepGraph

BACKGROUND = 0

# segment error tags (TrackSegment.errors); see OnlineTracker.frame_predictions
ALL_ERROR_TAGS = frozenset({"order", "out_of_order", "repeated", "anomaly"})
FRAME_ERROR_TAGS = frozenset({"repeated", "anomaly"})  # the segment's own frames are wrong


class EventType(str, Enum):
    STEP_STARTED = "step_started"
    SKIPPED = "skipped"
    OUT_OF_ORDER = "out_of_order"
    REPEATED = "repeated"
    OMITTED = "omitted"
    ANOMALY = "anomaly"  # step looks unusual vs. normal examples (prototype scorer)

    @property
    def is_error(self) -> bool:
        return self is not EventType.STEP_STARTED


@dataclass
class Event:
    type: EventType
    t: float              # when the tracker emitted it (seconds)
    step_id: int | None   # step that triggered it
    related: list[int] = field(default_factory=list)  # e.g. the skipped steps
    message: str = ""
    suggestion: str = ""  # recovery advice, filled by recovery.py

    @property
    def is_error(self) -> bool:
        return self.type.is_error

    def to_dict(self) -> dict:
        return {"type": self.type.value, "t": round(self.t, 2), "step_id": self.step_id,
                "related": self.related, "message": self.message,
                "suggestion": self.suggestion, "is_error": self.is_error}


@dataclass
class TrackSegment:
    label: int
    start: float
    end: float | None = None
    errors: set[str] = field(default_factory=set)


@dataclass
class TrackerConfig:
    """Tracker settings, tuned for the step classifier (`classifier.py`), which is
    what the app runs: `scripts/tune.py --scorer classifier --objective min-fa`
    on EgoPER tea training + validation normal videos with injected omissions and
    repeats, classifier refit per fold, never the test split. Rule: fewest false
    alerts per 10 min while keeping recall >= 0.9 x the untuned recall. Output:
    `results/tuned_tea_classifier.json`.

    Untuned values (Nov 30): ema_alpha 0.6, enter_threshold 0.35, min_consecutive 2,
    violation_min_prob 0.6, new knobs off. Hybrid prototype scorer tuning
    (`results/tuned_tea.json`, F1 objective) chose ema_alpha 0.6, enter_threshold
    0.35, min_consecutive 3, violation_min_prob 0.6, skip_prob_per_step 0.1,
    soft_done_prob 0.2; on tea test it cut false alerts 4.4 -> 1.0 per 10 min
    but alert recall 0.44 -> 0.15, so it is not used.

    Change them without code edits: `TrackerConfig.from_env()` (used whenever no
    config is passed) reads `SOUSVISION_<FIELD>` env vars, e.g.
    `SOUSVISION_ENTER_THRESHOLD=0.3`, and `SOUSVISION_TRACKER_CONFIG=<json>` for a
    whole file (a tune.py output or a plain {field: value} dict).
    """

    ema_alpha: float = 0.4         # weight of the newest frame
    enter_threshold: float = 0.3   # smoothed prob needed to call a step present
    min_consecutive: int = 3       # ticks a new label must persist (3 s at 1 fps)
    anomaly_threshold: float = 0.8 # mean anomaly over the window that raises an ANOMALY alert
    anomaly_window: int = 3        # ticks averaged for the anomaly alert
    violation_min_prob: float = 0.5  # a step change that breaks the graph needs this much
                                     # mean confidence, else it is held (likely a misread)
    skip_prob_per_step: float = 0.1  # extra confidence a skip alert needs per missing
                                     # step beyond the first
    soft_done_prob: float = 0.0    # a missing step whose smoothed prob peaked this high
                                   # since its last started ancestor counts as done; 0 = off
    max_skip_alert: int = 0        # a skip naming more steps than this is treated as a
                                   # recognition gap (steps assumed done); 0 = no limit

    @classmethod
    def preset(cls, scorer: str | None) -> dict:
        """Settings for a recogniser kind (see `PRESETS`). The class defaults are tuned
        for the step classifier; their sharp probabilities let the tracker smooth
        more and confirm later. On tea test the same settings cut zero shot text
        recall 0.54 -> 0.11 and hybrid 0.44 -> 0.20, so recognisers that were not
        tuned keep the original hand set values."""
        return dict(PRESETS[SCORER_PRESET.get(scorer or "classifier", "untuned")])

    @classmethod
    def for_scorer(cls, scorer: str | None, env=None, **overrides) -> "TrackerConfig":
        """`from_env` on top of the preset for this recogniser kind."""
        return cls.from_env(env, scorer=scorer, **overrides)

    @classmethod
    def from_env(cls, env=None, scorer: str | None = None, **overrides) -> "TrackerConfig":
        """Defaults (or the preset for `scorer`), then SOUSVISION_TRACKER_CONFIG (JSON
        file), then SOUSVISION_<FIELD> env vars, then `overrides` that are not None
        (e.g. CLI flags)."""
        env = os.environ if env is None else env
        vals: dict = cls.preset(scorer) if scorer else {}
        path = env.get("SOUSVISION_TRACKER_CONFIG")
        if path:
            data = json.loads(Path(path).read_text())
            data = data.get("tracker", data)
            vals.update({k: v for k, v in data.items() if not k.endswith("_temperature")})
        for f in fields(cls):
            raw = env.get(f"SOUSVISION_{f.name.upper()}")
            if raw not in (None, ""):
                vals[f.name] = raw
        vals.update({k: v for k, v in overrides.items() if v is not None})
        return cls.coerce(vals)

    @classmethod
    def coerce(cls, vals: dict) -> "TrackerConfig":
        """Build from a dict of strings or numbers; unknown keys raise."""
        defaults = cls()
        unknown = set(vals) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown tracker settings: {sorted(unknown)}")
        return cls(**{k: type(getattr(defaults, k))(float(v)) for k, v in vals.items()})

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def add_cli_args(cls, ap) -> None:
        """--<field> flags for an argparse parser (default None = env var or default)."""
        g = ap.add_argument_group("tracker (default: SOUSVISION_* env vars, then built in)")
        g.add_argument("--tracker-config", default=None,
                       help="JSON with tracker settings, e.g. results/tuned_tea.json")
        for f in fields(cls):
            g.add_argument(f"--{f.name.replace('_', '-')}", type=type(getattr(cls(), f.name)),
                           default=None)

    @classmethod
    def from_args(cls, args, scorer: str | None = None) -> "TrackerConfig":
        env = dict(os.environ)
        if getattr(args, "tracker_config", None):
            env["SOUSVISION_TRACKER_CONFIG"] = args.tracker_config
        return cls.from_env(env, scorer=scorer,
                            **{f.name: getattr(args, f.name, None) for f in fields(cls)})


# Per recogniser tracker presets. "classifier" = the class defaults (tuned, see the
# TrackerConfig docstring). "untuned" = the original hand set values, used by every
# recogniser that has not been tuned. The oracle (ground truth steps) runs the
# deployed tracker, so it uses the classifier preset.
PRESETS: dict[str, dict] = {
    "classifier": {},
    "untuned": {"ema_alpha": 0.6, "enter_threshold": 0.35, "min_consecutive": 2,
                "violation_min_prob": 0.6, "skip_prob_per_step": 0.0, "soft_done_prob": 0.0,
                "max_skip_alert": 0},
    # Zero shot text (any untaught recipe). It rarely confirms look alike middle steps
    # (assembly from the top looks the same throughout), so a confident later step made
    # every positive custom recipe run end in a big SKIPPED plus OMITTED alerts. A skip
    # naming more than 2 unseen steps is taken as a recognition gap; 1 or 2 still alert.
    # Sandwich videos (Dec 6, all steps in order): 5/4/5 alerts -> 0/1/0. Tea test
    # (text): alert F1 0.434 -> 0.433, precision 0.37 -> 0.53, false alerts per 10 min
    # 13.1 -> 4.7, omission alert recall 0.56 -> 0.33. skip_prob_per_step 0.2 also
    # cleaned the sandwich runs but cut tea recall 0.54 -> 0.08, so it is not used.
    "zero_shot": {"ema_alpha": 0.6, "enter_threshold": 0.35, "min_consecutive": 2,
                  "violation_min_prob": 0.6, "skip_prob_per_step": 0.0, "soft_done_prob": 0.0,
                  "max_skip_alert": 2},
}
SCORER_PRESET: dict[str, str] = {"classifier": "classifier", "oracle": "classifier",
                                 "text": "zero_shot"}


def scorer_kind(scorer) -> str:
    """Recogniser kind for preset lookup, from the scorer object."""
    name = type(scorer).__name__
    return {"ClassifierScorer": "classifier", "OracleScorer": "oracle", "TextScorer": "text",
            "PrototypeScorer": "proto", "HybridScorer": "hybrid",
            "ScriptedScorer": "scripted"}.get(name, "other")


class OnlineTracker:
    def __init__(self, graph: StepGraph, cfg: TrackerConfig | None = None):
        self.graph = graph
        self.cfg = cfg or TrackerConfig.from_env()
        self.labels = [BACKGROUND] + graph.ids
        self._col = {lab: i for i, lab in enumerate(self.labels)}
        self._topo = graph.topological_order()
        self._anc = {s: graph.ancestors(s) for s in graph.ids}
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.smoothed: np.ndarray | None = None
        self.active = BACKGROUND
        self.candidate: int | None = None
        self.candidate_count = 0
        self.candidate_t = 0.0
        self.candidate_conf: list[float] = []
        self.n_held = 0
        self.started: dict[int, float] = {}
        self.finished: set[int] = set()
        self.pending_skipped: dict[int, int] = {}  # skipped step -> step that revealed it
        self.skipped_t: dict[int, float] = {}       # when each pending skip was flagged
        self.inferred: set[int] = set()  # counted as done from weak evidence, never confirmed
        self.late: set[int] = set()
        self.repeated: set[int] = set()
        self.segments: list[TrackSegment] = [TrackSegment(BACKGROUND, 0.0)]
        self.events: list[Event] = []
        self.last_step: int | None = None
        self.last_main_step: int | None = None
        self.t = 0.0
        self._seg_anomaly: list[float] = []
        self._hist = np.zeros((0, len(self.labels)))  # smoothed probs per tick (soft evidence)
        self._hist_t = np.zeros(0)
        self._n_hist = 0

    # ------------------------------------------------------------------
    def update(self, t: float, probs: np.ndarray, anomaly: float | None = None) -> list[Event]:
        """Feed one tick. Returns the events emitted on this tick."""
        probs = np.asarray(probs, dtype=float)
        if probs.shape[0] != len(self.labels):
            raise ValueError(f"expected {len(self.labels)} probs, got {probs.shape[0]}")
        self.t = t
        a = self.cfg.ema_alpha
        self.smoothed = probs if self.smoothed is None else a * probs + (1 - a) * self.smoothed
        if self.cfg.soft_done_prob > 0:
            self._remember(t, self.smoothed)

        top = int(np.argmax(self.smoothed))
        label = self.labels[top] if self.smoothed[top] >= self.cfg.enter_threshold else BACKGROUND

        new_events: list[Event] = []
        if label == self.active:
            self.candidate, self.candidate_count = None, 0
        else:
            conf = float(self.smoothed[top])
            if label == self.candidate:
                self.candidate_count += 1
                self.candidate_conf.append(conf)
            else:
                self.candidate, self.candidate_count, self.candidate_t = label, 1, t
                self.candidate_conf = [conf]
            if self.candidate_count >= self.cfg.min_consecutive:
                recent = self.candidate_conf[-self.cfg.min_consecutive:]
                need = self._required_conf(label)
                if need is not None and np.mean(recent) < need:
                    self.n_held += 1  # hold: wait for clearer evidence before alerting
                else:
                    new_events += self._switch(label, self.candidate_t, t)
                    self.candidate, self.candidate_count = None, 0

        if anomaly is not None and self.active != BACKGROUND:
            self._seg_anomaly.append(anomaly)
            new_events += self._check_anomaly(t)

        self.events += new_events
        return new_events

    def _remember(self, t: float, smoothed: np.ndarray) -> None:
        if self._n_hist == len(self._hist_t):  # grow by doubling
            n = max(64, 2 * self._n_hist)
            self._hist = np.resize(self._hist, (n, len(self.labels)))
            self._hist_t = np.resize(self._hist_t, n)
        self._hist[self._n_hist] = smoothed
        self._hist_t[self._n_hist] = t
        self._n_hist += 1

    def _violates(self, label: int) -> bool:
        """Would starting `label` now raise a graph alert?"""
        return self._required_conf(label) is not None

    def _required_conf(self, label: int) -> float | None:
        """Mean confidence needed to accept `label` now, or None if it breaks no rule."""
        if label == BACKGROUND:
            return None
        step = self.graph.step(label)
        if label in self.started and label not in self.inferred:
            repeat = (not step.repeatable and label in self.finished
                      and label not in (self.last_step, self.last_main_step))
            return self.cfg.violation_min_prob if repeat else None
        alert, _ = self._plan_missing(label, self.t)
        if not alert:
            return None
        return self.cfg.violation_min_prob + self.cfg.skip_prob_per_step * (len(alert) - 1)

    def _plan_missing(self, label: int, t_ref: float) -> tuple[list[int], dict[int, float]]:
        """Ancestors of `label` never started: (steps to report as skipped,
        {step: time} of steps to count as done from weak evidence). No side effects."""
        anc = self._anc[label]
        missing = [a for a in self._topo
                   if a in anc and a not in self.started and a not in self.pending_skipped]
        inferred: dict[int, float] = {}
        alert: list[int] = []
        for a in missing:
            t_peak = None
            if self.cfg.soft_done_prob > 0:
                starts = [self.started.get(x, inferred.get(x)) for x in self._anc[a]]
                t_peak = self._soft_peak(a, max((x for x in starts if x is not None), default=0.0))
            if t_peak is None:
                alert.append(a)
            else:
                inferred[a] = t_peak
        if self.cfg.max_skip_alert and len(alert) > self.cfg.max_skip_alert:
            inferred.update({a: t_ref for a in alert})
            alert = []
        return alert, inferred

    def _soft_peak(self, step_id: int, since: float) -> float | None:
        """Time of the highest smoothed prob of `step_id` since `since`, if it reached
        `soft_done_prob`; else None."""
        n = self._n_hist
        i0 = int(np.searchsorted(self._hist_t[:n], since, side="left"))
        if i0 >= n:
            return None
        col = self._hist[i0:n, self._col[step_id]]
        k = int(np.argmax(col))
        return float(self._hist_t[i0 + k]) if col[k] >= self.cfg.soft_done_prob else None

    def _check_anomaly(self, t: float) -> list[Event]:
        seg = self.segments[-1]
        w = self.cfg.anomaly_window
        if "anomaly" in seg.errors or len(self._seg_anomaly) < w:
            return []
        score = float(np.mean(self._seg_anomaly[-w:]))
        if score < self.cfg.anomaly_threshold:
            return []
        seg.errors.add("anomaly")
        name = self.graph.step(seg.label).name
        return [Event(EventType.ANOMALY, t, seg.label,
                      message=f"Something looks off while doing \"{name}\". Double check this step.")]

    def _switch(self, label: int, t0: float, t_now: float) -> list[Event]:
        events: list[Event] = []
        prev = self.segments[-1]
        prev.end = t0
        if prev.label != BACKGROUND:
            self.finished.add(prev.label)
        seg = TrackSegment(label, t0)
        self.segments.append(seg)
        self.active = label
        self._seg_anomaly = []
        if label == BACKGROUND:
            return events

        step = self.graph.step(label)
        if label in self.inferred:  # counted as done earlier, now actually seen: a first start
            self.inferred.discard(label)
            self.finished.discard(label)
            del self.started[label]
        # back to the same step after a pause, or after only repeatable side steps
        # (e.g. stirring in between), is a continuation, not a repeat
        continuation = label in (self.last_step, self.last_main_step)
        self.last_step = label
        if not step.repeatable:
            self.last_main_step = label
        if label in self.started:
            if not step.repeatable and label in self.finished and not continuation:
                seg.errors.add("repeated")
                self.repeated.add(label)
                events.append(Event(EventType.REPEATED, t_now, label,
                                    message=f"You already did \"{step.name}\" earlier."))
            return events

        self.started[label] = t0
        events.append(Event(EventType.STEP_STARTED, t_now, label, message=f"Now: {step.name}"))

        if label in self.pending_skipped:
            blocker = self.pending_skipped.pop(label)
            seg.errors.add("out_of_order")
            self.late.add(label)
            events.append(Event(EventType.OUT_OF_ORDER, t_now, label, related=[blocker],
                                message=f"\"{step.name}\" is being done late, after "
                                        f"\"{self.graph.step(blocker).name}\"."))

        alert, inferred = self._plan_missing(label, t0)
        for a, ta in inferred.items():
            self.started[a] = ta
            self.finished.add(a)
            self.inferred.add(a)
        missing = sorted(alert)
        if missing:
            seg.errors.add("order")
            for m in missing:
                self.pending_skipped[m] = label
                self.skipped_t[m] = t_now
            names = ", ".join(f"\"{self.graph.step(m).name}\"" for m in missing)
            events.append(Event(EventType.SKIPPED, t_now, label, related=missing,
                                message=f"Looks like you skipped {names} before \"{step.name}\"."))
        return events

    # ------------------------------------------------------------------
    def finalize(self, t_end: float | None = None) -> list[Event]:
        t_end = self.t if t_end is None else t_end
        self.segments[-1].end = t_end
        if self.active != BACKGROUND:
            self.finished.add(self.active)
        self.active = BACKGROUND
        events = []
        if self.cfg.soft_done_prob > 0:  # weak evidence it was done after the alert: late
            for s in sorted(self.pending_skipped):
                t_peak = self._soft_peak(s, self.skipped_t.get(s, 0.0))
                if t_peak is not None:
                    self.pending_skipped.pop(s)
                    self.started[s] = t_peak
                    self.late.add(s)
        for s in sorted(self.pending_skipped):
            events.append(Event(EventType.OMITTED, t_end, s, related=[self.pending_skipped[s]],
                                message=f"\"{self.graph.step(s).name}\" was never done."))
        self.events += events
        return events

    # ------------------------------------------------------------------
    def step_status(self) -> dict[int, str]:
        out = {}
        for sid in self.graph.ids:
            if sid == self.active:
                out[sid] = "active"
            elif sid in self.pending_skipped:
                out[sid] = "skipped"
            elif sid in self.late:
                out[sid] = "late"
            elif sid in self.finished:
                out[sid] = "done"
            else:
                out[sid] = "todo"
        return out

    def next_steps(self) -> list[int]:
        """What the cook should do next: skipped steps still owed (go back and do
        them), then every not yet started step whose predecessors have all started,
        in recipe order. While a step is active its successors already show up."""
        owed = sorted(self.pending_skipped)
        ready = [s for s in self.graph.topological_order()
                 if s not in self.started and s not in self.pending_skipped
                 and all(p in self.started for p in self.graph.predecessors(s))]
        return owed + ready

    def predicted_steps(self) -> set[int]:
        return set(self.started)

    def frame_predictions(self, fps: float, n_frames: int,
                          paint: frozenset[str] = ALL_ERROR_TAGS) -> tuple[np.ndarray, np.ndarray]:
        """Frame wise (labels, graph_error_flags) reconstructed from confirmed segments.

        By default every segment with a graph or anomaly flag is painted, including
        the step that revealed a skip. `paint=FRAME_ERROR_TAGS` paints only repeats
        and anomalies. The reasoning was that a skip is a missing step with no frames,
        but on EgoPER tea (Nov 30) that collapsed error segment F1 (oracle 30.2 -> 0.0,
        classifier 8.2 -> 3.1): the step that reveals a skip or an out of order move
        is usually annotated as an error itself, because slips, corrections and
        modifications push the sequence off the graph. Kept as an ablation."""
        labels = np.zeros(n_frames, dtype=np.int64)
        errors = np.zeros(n_frames, dtype=bool)
        for seg in self.segments:
            a = int(round(seg.start * fps))
            b = n_frames if seg.end is None else int(round(seg.end * fps))
            labels[a:b] = seg.label
            if seg.errors & paint:
                errors[a:b] = True
        return labels, errors
