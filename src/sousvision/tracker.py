"""Online, graph constrained step tracker.

Each tick receives a probability vector over labels [0 (background), *step_ids].
The tracker smooths it, confirms a step change only after it persists for
`min_consecutive` ticks, and checks every newly started step against the recipe
graph:

* started before all of its ancestors           -> SKIPPED alert (ancestors still pending)
* a pending skipped step shows up later          -> OUT_OF_ORDER (it was done late)
* a finished, non repeatable step starts again   -> REPEATED alert
* a skipped step never shows up by the end       -> OMITTED (from finalize)

This is the MVP decoder. The planned upgrade is an HMM whose transition prior
favours graph consistent moves (see CLAUDE.md, milestone M3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .graph import StepGraph

BACKGROUND = 0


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
    ema_alpha: float = 0.6         # weight of the newest frame
    enter_threshold: float = 0.35  # smoothed prob needed to call a step present
    min_consecutive: int = 2       # ticks a new label must persist (2 s at 1 fps)
    anomaly_threshold: float = 0.8 # mean anomaly over the window that raises an ANOMALY alert
    anomaly_window: int = 3        # ticks averaged for the anomaly alert
    violation_min_prob: float = 0.6  # a step change that breaks the graph needs this much
                                     # mean confidence, else it is held (likely a misread)


class OnlineTracker:
    def __init__(self, graph: StepGraph, cfg: TrackerConfig | None = None):
        self.graph = graph
        self.cfg = cfg or TrackerConfig()
        self.labels = [BACKGROUND] + graph.ids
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
        self.late: set[int] = set()
        self.repeated: set[int] = set()
        self.segments: list[TrackSegment] = [TrackSegment(BACKGROUND, 0.0)]
        self.events: list[Event] = []
        self.last_step: int | None = None
        self.last_main_step: int | None = None
        self.t = 0.0
        self._seg_anomaly: list[float] = []

    # ------------------------------------------------------------------
    def update(self, t: float, probs: np.ndarray, anomaly: float | None = None) -> list[Event]:
        """Feed one tick. Returns the events emitted on this tick."""
        probs = np.asarray(probs, dtype=float)
        if probs.shape[0] != len(self.labels):
            raise ValueError(f"expected {len(self.labels)} probs, got {probs.shape[0]}")
        self.t = t
        a = self.cfg.ema_alpha
        self.smoothed = probs if self.smoothed is None else a * probs + (1 - a) * self.smoothed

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
                if self._violates(label) and np.mean(recent) < self.cfg.violation_min_prob:
                    self.n_held += 1  # hold: wait for clearer evidence before alerting
                else:
                    new_events += self._switch(label, self.candidate_t, t)
                    self.candidate, self.candidate_count = None, 0

        if anomaly is not None and self.active != BACKGROUND:
            self._seg_anomaly.append(anomaly)
            new_events += self._check_anomaly(t)

        self.events += new_events
        return new_events

    def _violates(self, label: int) -> bool:
        """Would starting `label` now raise a graph alert?"""
        if label == BACKGROUND:
            return False
        step = self.graph.step(label)
        if label in self.started:
            return (not step.repeatable and label in self.finished
                    and label not in (self.last_step, self.last_main_step))
        return any(a not in self.started and a not in self.pending_skipped
                   for a in self.graph.ancestors(label))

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

        missing = sorted(a for a in self.graph.ancestors(label)
                         if a not in self.started and a not in self.pending_skipped)
        if missing:
            seg.errors.add("order")
            for m in missing:
                self.pending_skipped[m] = label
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

    def frame_predictions(self, fps: float, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
        """Frame wise (labels, graph_error_flags) reconstructed from confirmed segments."""
        labels = np.zeros(n_frames, dtype=np.int64)
        errors = np.zeros(n_frames, dtype=bool)
        for seg in self.segments:
            a = int(round(seg.start * fps))
            b = n_frames if seg.end is None else int(round(seg.end * fps))
            labels[a:b] = seg.label
            if seg.errors:
                errors[a:b] = True
        return labels, errors
