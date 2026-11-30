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


# Softmax temperatures. SigLIP cosine similarities sit close together, so 0.03
# left the probabilities flat: on EgoPER tea only 3% of frames reached the
# tracker's 0.35 entry threshold with prototypes. 0.005 (prototypes) and 0.01
# (text) put the top label above it on most frames. Tune on validation.
TEXT_TEMPERATURE = 0.01
PROTO_TEMPERATURE = 0.005


def build_scorer(kind: str, graph: StepGraph, encoder=None, prototypes: str | Path | None = None,
                 temperature: float | None = None, proto_temperature: float | None = None,
                 w_text: float = 0.3):
    t_text = temperature or TEXT_TEMPERATURE
    if kind == "scripted":
        return ScriptedScorer(graph)
    if kind == "text":
        return TextScorer.from_graph(graph, encoder, t_text)
    if not prototypes or not Path(prototypes).exists():
        raise FileNotFoundError(f"scorer '{kind}' needs a prototypes file (got {prototypes})")
    proto = PrototypeScorer.load(prototypes)
    proto.temperature = proto_temperature or PROTO_TEMPERATURE
    if proto.labels != [0] + graph.ids:
        raise ValueError("prototype labels do not match the recipe graph")
    if kind == "proto":
        return proto
    if kind == "hybrid":
        return HybridScorer(TextScorer.from_graph(graph, encoder, t_text), proto, w_text)
    raise ValueError(f"unknown scorer {kind!r}")
