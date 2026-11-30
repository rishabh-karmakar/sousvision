"""Confidence gate and large VLM escalation (research question: cascade cost vs accuracy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import llm
from .graph import StepGraph


@dataclass
class GateConfig:
    min_top1: float = 0.45    # escalate when the best label is below this...
    min_margin: float = 0.10  # ...or too close to the runner up
    cooldown_s: float = 5.0   # at most one escalation per this many seconds


class ConfidenceGate:
    def __init__(self, cfg: GateConfig | None = None):
        self.cfg = cfg or GateConfig()
        self.last_t = -1e9
        self.n_checked = 0
        self.n_uncertain = 0
        self.n_escalated = 0

    def uncertain(self, probs: np.ndarray) -> bool:
        p = np.sort(probs)[::-1]
        return p[0] < self.cfg.min_top1 or (len(p) > 1 and p[0] - p[1] < self.cfg.min_margin)

    def should_escalate(self, probs: np.ndarray, t: float) -> bool:
        self.n_checked += 1
        if not self.uncertain(probs):
            return False
        self.n_uncertain += 1
        if t - self.last_t < self.cfg.cooldown_s:
            return False
        self.last_t = t
        self.n_escalated += 1
        return True

    def stats(self) -> dict:
        n = max(self.n_checked, 1)
        return {"checked": self.n_checked, "uncertain_rate": self.n_uncertain / n,
                "escalation_rate": self.n_escalated / n}


class VLMEscalator:
    """Asks a larger VLM which step is visible in the last few frames."""

    SYSTEM = ("You watch first person cooking video. Given the recipe steps and recent "
              "frames, answer which ONE step the person is doing right now. Reply only "
              'with JSON: {"step_id": <int or null>}. Use null if no step is happening.')

    def __init__(self, graph: StepGraph, timeout: float = 8.0):
        self.graph = graph
        self.timeout = timeout

    @staticmethod
    def enabled() -> bool:
        return llm.available("vlm")

    def classify(self, jpegs: list[bytes], candidates: list[int] | None = None) -> int | None:
        ids = candidates or self.graph.ids
        listing = "\n".join(f"{i}: {self.graph.step(i).name}" for i in ids)
        try:
            out = llm.vision_json(self.SYSTEM, f"Steps:\n{listing}", jpegs, timeout=self.timeout)
            sid = out.get("step_id")
            return int(sid) if sid is not None and int(sid) in self.graph.ids else None
        except Exception as e:
            print(f"[gate] VLM escalation failed: {e!r}")
            return None


def one_hot_probs(labels: list[int], label: int | None, confidence: float = 0.9) -> np.ndarray:
    p = np.full(len(labels), (1 - confidence) / max(len(labels) - 1, 1))
    p[labels.index(label if label is not None else 0)] = confidence
    return p
