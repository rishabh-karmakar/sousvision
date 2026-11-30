"""Build scorers and encoders from CLI style options."""

from __future__ import annotations

import json
import os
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
# (text) put the top label above it on most frames. scripts/tune.py sweeps them;
# override with SOUSVISION_TEXT_TEMPERATURE / SOUSVISION_PROTO_TEMPERATURE, or
# with the text_temperature / proto_temperature of a SOUSVISION_TRACKER_CONFIG file.
TEXT_TEMPERATURE = 0.01
PROTO_TEMPERATURE = 0.005


def temperatures(env=None) -> tuple[float, float]:
    """(text, prototype) softmax temperatures: env vars, then the tracker config
    file, then the defaults above."""
    env = os.environ if env is None else env
    file_vals: dict = {}
    if env.get("SOUSVISION_TRACKER_CONFIG"):
        file_vals = json.loads(Path(env["SOUSVISION_TRACKER_CONFIG"]).read_text())
    out = []
    for key, default in (("text_temperature", TEXT_TEMPERATURE),
                         ("proto_temperature", PROTO_TEMPERATURE)):
        raw = env.get(f"SOUSVISION_{key.upper()}") or file_vals.get(key) or default
        out.append(float(raw))
    return out[0], out[1]


def build_scorer(kind: str, graph: StepGraph, encoder=None, prototypes: str | Path | None = None,
                 temperature: float | None = None, proto_temperature: float | None = None,
                 w_text: float = 0.3):
    env_text, env_proto = temperatures()
    t_text = temperature or env_text
    if kind == "scripted":
        return ScriptedScorer(graph)
    if kind == "text":
        return TextScorer.from_graph(graph, encoder, t_text)
    if not prototypes or not Path(prototypes).exists():
        raise FileNotFoundError(f"scorer '{kind}' needs a prototypes file (got {prototypes})")
    proto = PrototypeScorer.load(prototypes)
    proto.temperature = proto_temperature or env_proto
    if proto.labels != [0] + graph.ids:
        raise ValueError("prototype labels do not match the recipe graph")
    if kind == "proto":
        return proto
    if kind == "hybrid":
        return HybridScorer(TextScorer.from_graph(graph, encoder, t_text), proto, w_text)
    raise ValueError(f"unknown scorer {kind!r}")
