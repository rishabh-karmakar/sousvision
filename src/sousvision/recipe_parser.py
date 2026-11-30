"""Recipe text -> StepGraph.

With an LLM configured, the model returns steps plus ordering constraints as
JSON (research question: how close are LLM graphs to annotated ones?). Without
one, a heuristic turns numbered or line separated instructions into a linear
chain, which is always a valid (if over strict) graph.
"""

from __future__ import annotations

import re

from . import llm
from .graph import Step, StepGraph

SYSTEM = """You convert cooking recipes into a step graph for a vision system that \
watches someone cook. Return ONLY JSON with this shape:
{"name": str,
 "steps": [{"id": int, "name": str, "description": str, "ingredients": [str], \
"tools": [str], "repeatable": bool}],
 "edges": [[before_id, after_id], ...]}
Rules:
- One step = one visible physical action (e.g. "pour hot water into the mug"). \
Split compound sentences; drop steps nobody can see (e.g. "wait", "enjoy").
- ids start at 1.
- "description" is a short visual description of hands doing the action, \
used to match video frames.
- Add an edge only when the order truly matters. Independent steps get no edge \
between them. No cycles.
- repeatable=true only for actions that naturally happen many times (stirring, flipping)."""


def parse_recipe(text: str, name: str = "recipe", use_llm: bool | None = None) -> StepGraph:
    use_llm = llm.available("llm") if use_llm is None else use_llm
    if use_llm:
        try:
            data = llm.chat_json(SYSTEM, f"Recipe name: {name}\n\n{text}")
            data.setdefault("name", name)
            data["source"] = "llm"
            graph = StepGraph.from_dict(data)
            if graph.steps:
                return graph
        except Exception as e:  # bad JSON, cycle, timeout: fall back, never crash the app
            print(f"[recipe_parser] LLM parse failed ({e!r}); using heuristic")
    return heuristic_parse(text, name)


_BULLET = re.compile(r"^\s*(?:step\s*)?(?:\d+[.)]|[-*•])\s*", re.IGNORECASE)
_NUMBERED = re.compile(r"^\s*(?:step\s*)?\d+[.)]\s*", re.IGNORECASE)
_SKIP_HEADER = re.compile(r"^(ingredients?|equipment|you will need|serves|yield|notes?)\b:?", re.I)
_KEEP_HEADER = re.compile(r"^(directions|instructions|method|steps|preparation)\b:?", re.I)


def heuristic_parse(text: str, name: str = "recipe") -> StepGraph:
    lines: list[str] = []
    keep = True
    for ln in (x.strip() for x in text.splitlines()):
        if not ln:
            continue
        if _SKIP_HEADER.match(ln):
            keep = False
            continue
        if _KEEP_HEADER.match(ln):
            keep = True
            continue
        if keep:
            lines.append(ln)
    numbered = [ln for ln in lines if _NUMBERED.match(ln)]
    lines = numbered or lines
    steps: list[str] = []
    for ln in lines:
        ln = _BULLET.sub("", ln).strip()
        if not ln:
            continue
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", ln) if len(p.strip()) > 3]
        steps.extend(p.rstrip(".") for p in parts)
    if not steps:
        raise ValueError("could not find any steps in the recipe text")
    graph = StepGraph.linear(name, steps)
    for s in graph.steps:
        s.description = s.name
        s.repeatable = bool(re.search(r"\b(stir|flip|whisk|mix)\b", s.name, re.I))
    return graph
