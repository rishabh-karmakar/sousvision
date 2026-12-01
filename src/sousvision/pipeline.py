"""End to end: frame -> embedding -> step probs -> (gate / VLM) -> tracker -> alerts.

Used by the live web app and by the offline EgoPER runner, so both share one code path.
"""

from __future__ import annotations

import io
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .gate import ConfidenceGate, VLMEscalator, one_hot_probs
from .graph import StepGraph
from .recovery import suggest
from .scorer import ScriptedScorer
from .tracker import Event, OnlineTracker, TrackerConfig, scorer_kind


@dataclass
class TickResult:
    t: float
    label: int
    probs: list[float]
    events: list[Event]
    escalated: bool = False
    anomaly: float | None = None
    latency_ms: dict = field(default_factory=dict)


class SousVision:
    def __init__(self, graph: StepGraph, scorer, encoder=None,
                 tracker_cfg: TrackerConfig | None = None,
                 gate: ConfidenceGate | None = None, escalator: VLMEscalator | None = None,
                 recovery: bool = True, recovery_llm: bool | None = False, aligner=None):
        self.graph = graph
        self.encoder = encoder
        self.scorer = scorer
        if tracker_cfg is None:  # settings tuned for this kind of recogniser, plus env overrides
            tracker_cfg = TrackerConfig.for_scorer(scorer_kind(scorer))
        self.tracker = OnlineTracker(graph, tracker_cfg)
        self.gate = gate
        self.escalator = escalator
        self.recovery = recovery
        self.recovery_llm = recovery_llm
        self.recent_jpegs: deque[bytes] = deque(maxlen=3)
        # optional align.AlignMonitor: segment level "this step looks wrong" alerts
        # from the graph alignment error detector, next to the tracker's own
        self.aligner = aligner
        if aligner is not None:
            if aligner.labels != self.tracker.labels:
                raise ValueError("aligner and tracker label orders differ")
            aligner.reset()
        if scorer.labels != self.tracker.labels:
            raise ValueError("scorer and tracker label orders differ")
        if hasattr(scorer, "reset"):  # temporal pooling buffers start fresh each session
            scorer.reset()

    # ---- live path ----
    def process_image(self, image, t: float, jpeg: bytes | None = None) -> TickResult:
        t0 = time.perf_counter()
        if isinstance(self.scorer, ScriptedScorer):
            return self.process_probs(self.scorer.probs_at(t), t, enc_ms=0.0)
        if jpeg is None:
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=80)
            jpeg = buf.getvalue()
        self.recent_jpegs.append(jpeg)
        emb = self.encoder.embed_images([image])[0]
        enc_ms = (time.perf_counter() - t0) * 1000
        return self.process_embedding(emb, t, enc_ms=enc_ms)

    # ---- shared path (offline eval feeds cached embeddings here) ----
    def process_embedding(self, emb: np.ndarray, t: float, enc_ms: float = 0.0) -> TickResult:
        t0 = time.perf_counter()
        probs = self.scorer.probs(emb)
        escalated = False
        if self.gate is not None and self.gate.should_escalate(probs, t):
            escalated = True
            if self.escalator is not None and self.recent_jpegs:
                sid = self.escalator.classify(list(self.recent_jpegs))
                probs = one_hot_probs(self.scorer.labels, sid)
        label_guess = self.scorer.labels[int(np.argmax(probs))]
        anomaly = self.scorer.anomaly(emb, label_guess) if label_guess else None
        return self.process_probs(probs, t, anomaly=anomaly, escalated=escalated,
                                  enc_ms=enc_ms, t_start=t0)

    def process_probs(self, probs: np.ndarray, t: float, anomaly: float | None = None,
                      escalated: bool = False, enc_ms: float = 0.0,
                      t_start: float | None = None) -> TickResult:
        t0 = t_start or time.perf_counter()
        events = self.tracker.update(t, probs, anomaly=anomaly)
        if self.aligner is not None:
            extra = self.aligner.update(t, probs)
            self.tracker.events.extend(extra)
            events = events + extra
        self._attach_suggestions(events)
        return TickResult(t=t, label=self.tracker.active, probs=[float(p) for p in probs],
                          events=events, escalated=escalated, anomaly=anomaly,
                          latency_ms={"encode": round(enc_ms, 1),
                                      "decide": round((time.perf_counter() - t0) * 1000, 1)})

    def finalize(self, t: float | None = None) -> list[Event]:
        events = self.tracker.finalize(t)
        if self.aligner is not None:
            extra = self.aligner.finalize(t)
            self.tracker.events.extend(extra)
            events = events + extra
        self._attach_suggestions(events)
        return events

    def _attach_suggestions(self, events: list[Event]) -> None:
        if not self.recovery:
            return
        done = sorted(self.tracker.finished)
        for e in events:
            if e.is_error:
                e.suggestion = suggest(e, self.graph, done, use_llm=self.recovery_llm)

    # ---- UI state ----
    def state(self) -> dict:
        status = self.tracker.step_status()
        return {
            "recipe": self.graph.name,
            "active": self.tracker.active,
            "steps": [{"id": s.id, "name": s.name, "status": status[s.id]} for s in self.graph.steps],
            "next": [{"id": i, "name": self.graph.step(i).name, "owed": status[i] == "skipped"}
                     for i in self.tracker.next_steps()],
            "events": [e.to_dict() for e in self.tracker.events if e.type.value != "step_started"][-20:],
            "gate": self.gate.stats() if self.gate else None,
            "align": self.aligner.state() if self.aligner is not None else None,
        }
