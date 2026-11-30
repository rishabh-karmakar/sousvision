"""Recovery suggestions ("rerouting") when a step goes wrong."""

from __future__ import annotations

from . import llm
from .graph import StepGraph
from .tracker import Event, EventType

SYSTEM = ("You are a calm sous chef. The cook just made a mistake. In ONE or TWO short "
          "sentences, tell them the most practical way to save the dish and what to do "
          "next. No preamble.")


def too_late(step_id: int, graph: StepGraph, started: set[int]) -> bool:
    """Can the cook no longer just do this step late? Only when the recipe says so:
    its fixable_until step has already started."""
    until = graph.step(step_id).fixable_until
    return until is not None and until in started


def _late_fix(step_id: int, graph: StepGraph) -> str:
    s = graph.step(step_id)
    out = f"It's too late for {s.name.lower()}."
    if s.fix:
        out += f" Instead: {s.fix}"
    elif s.if_skipped:
        out += f" Expect this: {s.if_skipped}"
    return out


def template_suggestion(event: Event, graph: StepGraph, done_steps: list[int] | None = None) -> str:
    """Advice from the recipe's own recovery notes and the step graph: do it now
    while still possible, otherwise the stored workaround, otherwise the likely outcome."""
    name = lambda i: graph.step(i).name  # noqa: E731
    started = set(done_steps or []) | ({event.step_id} if event.step_id is not None else set())
    if event.type is EventType.SKIPPED and event.related:
        now = [i for i in event.related if not too_late(i, graph, started)]
        late = [i for i in event.related if too_late(i, graph, started)]
        parts = []
        if now:
            why = graph.step(now[0]).if_skipped
            parts.append(f"Pause and do {', '.join(name(i) for i in now)} now, then continue with "
                         f"{name(event.step_id)}." + (f" Otherwise {why[:1].lower() + why[1:]}" if why else ""))
        parts += [_late_fix(i, graph) for i in late]
        return " ".join(parts)
    if event.type is EventType.OMITTED and event.step_id is not None:
        s = graph.step(event.step_id)
        # the session is over: the stored workaround (or outcome) beats "add it now"
        if s.fix or s.if_skipped or too_late(event.step_id, graph, started):
            return _late_fix(event.step_id, graph)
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
    return template_suggestion(event, graph, done_steps)
