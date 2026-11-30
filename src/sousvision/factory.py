"""Build scorers and encoders from CLI style options."""

from __future__ import annotations

from pathlib import Path

from .graph import StepGraph
from .scorer import HybridScorer, PrototypeScorer, ScriptedScorer, TextScorer


def build_encoder(kind: str = "siglip", model: str | None = None, lora: str | None = None):
    if kind == "fake":
        from .encoder import FakeEncoder
        return FakeEncoder()
    from .encoder import DEFAULT_MODEL, SiglipEncoder
    return SiglipEncoder(model or DEFAULT_MODEL, lora_path=lora)


def build_scorer(kind: str, graph: StepGraph, encoder=None, prototypes: str | Path | None = None,
                 temperature: float = 0.03, w_text: float = 0.3):
    if kind == "scripted":
        return ScriptedScorer(graph)
    if kind == "text":
        return TextScorer.from_graph(graph, encoder, temperature)
    if not prototypes or not Path(prototypes).exists():
        raise FileNotFoundError(f"scorer '{kind}' needs a prototypes file (got {prototypes})")
    proto = PrototypeScorer.load(prototypes)
    if proto.labels != [0] + graph.ids:
        raise ValueError("prototype labels do not match the recipe graph")
    if kind == "proto":
        return proto
    if kind == "hybrid":
        return HybridScorer(TextScorer.from_graph(graph, encoder, temperature), proto, w_text)
    raise ValueError(f"unknown scorer {kind!r}")
