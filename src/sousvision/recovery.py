"""Recovery suggestions ("rerouting") when a step goes wrong."""

from __future__ import annotations

from . import llm
from .graph import StepGraph
from .tracker import Event, EventType

SYSTEM = ("You are a calm sous chef. The cook just made a mistake. In ONE or TWO short "
          "sentences, tell them the most practical way to save the dish and what to do "
          "next. No preamble.")


def template_suggestion(event: Event, graph: StepGraph) -> str:
    name = lambda i: graph.step(i).name  # noqa: E731
    if event.type is EventType.SKIPPED and event.related:
        missing = ", ".join(name(i) for i in event.related)
        return f"Pause and do {missing} now if you still can, then continue with {name(event.step_id)}."
    if event.type is EventType.REPEATED:
        return f"{name(event.step_id)} was already done. Check if doubling it changes the dish and adjust before moving on."
    if event.type is EventType.OUT_OF_ORDER:
        return f"Doing {name(event.step_id)} late is usually fine. Check that it still mixes in properly."
    if event.type is EventType.OMITTED:
        return f"{name(event.step_id)} never happened. Add it now if the dish allows it."
    if event.type is EventType.ANOMALY:
        return f"Take a second look at {name(event.step_id)} before moving on."
    return ""


def suggest(event: Event, graph: StepGraph, done_steps: list[int], use_llm: bool | None = None) -> str:
    if not event.is_error or event.step_id is None:
        return ""
    use_llm = llm.available("llm") if use_llm is None else use_llm
    if use_llm:
        recipe = "\n".join(f"{s.id}. {s.name}" for s in graph.steps)
        done = ", ".join(graph.step(i).name for i in done_steps) or "nothing yet"
        try:
            return llm.chat_text(SYSTEM, f"Recipe:\n{recipe}\n\nDone so far: {done}\n"
                                         f"Problem: {event.message}")
        except Exception as e:
            print(f"[recovery] LLM failed: {e!r}")
    return template_suggestion(event, graph)
