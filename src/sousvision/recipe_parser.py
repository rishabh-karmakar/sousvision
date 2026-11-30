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
"tools": [str], "repeatable": bool, "if_skipped": str, "fix": str, "fixable_until": int|null}],
 "edges": [[before_id, after_id], ...]}
Rules:
- One step = one visible physical action (e.g. "pour hot water into the mug"). \
Split compound sentences; drop steps nobody can see (e.g. "wait", "enjoy").
- ids start at 1.
- "description" is a short visual description of hands doing the action, \
used to match video frames.
- Add an edge only when the order truly matters. Independent steps get no edge \
between them. No cycles.
- repeatable=true only for actions that naturally happen many times (stirring, flipping).
- "if_skipped": one short sentence on what goes wrong in the dish without this step \
("the pasta tastes flat"). Empty if nothing visible changes.
- "fix": one short sentence on how to save the dish once it is too late to simply do \
the step ("stir a pinch of salt into the sauce"). Empty if doing it late is fine.
- "fixable_until": id of the first step after which this one can no longer simply be \
done late (e.g. salting the water stops working once the pasta is drained), or null."""


def parse_recipe(text: str, name: str = "recipe", use_llm: bool | None = None) -> StepGraph:
    use_llm = llm.available("llm") if use_llm is None else use_llm
    if use_llm:
        try:
            # a local 9B model on a laptop GPU takes 30 to 90 s including its load
            data = llm.chat_json(SYSTEM, f"Recipe name: {name}\n\n{text}", timeout=180.0,
                                 max_tokens=2000)
            data.setdefault("name", name)
            data["source"] = "llm"
            graph = StepGraph.from_dict(data)
            for s in graph.steps:  # drop dangling or self references from the model
                if s.fixable_until not in graph.ids or s.fixable_until == s.id:
                    s.fixable_until = None
            if graph.steps:
                return graph
        except Exception as e:  # bad JSON, cycle, timeout: fall back, never crash the app
            print(f"[recipe_parser] LLM parse failed ({e!r}); using heuristic")
    return heuristic_parse(text, name)


_BULLET = re.compile(r"^\s*(?:step\s*)?(?:\d+[.):]|[-*•])\s*", re.IGNORECASE)
_NUMBERED = re.compile(r"^\s*(?:step\s*)?\d+[.):]\s*", re.IGNORECASE)
_SKIP_HEADER = re.compile(r"^#*\s*(ingredients?|equipment|you will need|serves|servings|yield|"
                          r"notes?|nutrition|prep time|cook time|total time)\b:?", re.I)
_KEEP_HEADER = re.compile(r"^#*\s*(directions|instructions|method|steps|preparation)\b:?\s*$", re.I)
_UNITS = (r"cups?|c\.|tbsps?|tablespoons?|tsps?|teaspoons?|g|grams?|kg|ml|l|liters?|litres?|oz|"
          r"ounces?|lbs?|pounds?|pinch(es)?|cloves?|slices?|cans?|sticks?|handful|dash")
# "2 cups flour", "1/2 tsp salt", "3 eggs": ingredient list lines, not steps
_QUANTITY = re.compile(rf"^[-*•]?\s*[\d½¼¾⅓⅔⅛/.,\s-]+\s*(({_UNITS})\b|[a-z]+s?$)", re.I)
# things nobody can see on camera
_INVISIBLE = re.compile(r"^(enjoy|serve (immediately|warm|hot)|bon app|wait\b|let (it |them )?"
                        r"(rest|cool|sit|stand)|allow to (rest|cool)|repeat\b|season to taste$|"
                        r"done\b|that'?s it)", re.I)
_REPEATABLE = re.compile(r"\b(stir|flip|whisk|mix|toss|baste|knead|shake)\b", re.I)


def _is_title(line: str, nxt: str | None) -> bool:
    """A short first line with no final punctuation, followed by a header or a blank line."""
    return (len(line) < 60 and not re.search(r"[.!?:]$", line)
            and (nxt is None or nxt == "" or bool(_SKIP_HEADER.match(nxt) or _KEEP_HEADER.match(nxt))))


def heuristic_parse(text: str, name: str = "recipe") -> StepGraph:
    raw = [x.strip() for x in text.replace("\r", "").splitlines()]
    first = next((i for i, x in enumerate(raw) if x), None)
    if first is not None and _is_title(raw[first], raw[first + 1] if first + 1 < len(raw) else None):
        raw[first] = ""
    lines: list[str] = []
    keep = True
    for ln in raw:
        if not ln:
            continue
        m = _SKIP_HEADER.match(ln)
        if m:
            # "Ingredients: 3 eggs, butter" holds its list inline; only a bare header
            # starts a section to skip
            if not ln[m.end():].strip(" :"):
                keep = False
            continue
        if _KEEP_HEADER.match(ln):
            keep = True
            continue
        # "3. Drain" is a numbered step, not "3 eggs"; only unnumbered lines can be quantities
        if keep and (_NUMBERED.match(ln) or not _QUANTITY.match(ln)):
            lines.append(ln)
    numbered = [ln for ln in lines if _NUMBERED.match(ln) or _BULLET.match(ln)]
    if numbered:
        lines = numbered
    else:  # prose: rejoin lines that were wrapped mid sentence
        joined: list[str] = []
        for ln in lines:
            if joined and not re.search(r"[.!?:]$", joined[-1]) and ln[:1].islower():
                joined[-1] += " " + ln
            else:
                joined.append(ln)
        lines = joined
    groups: list[list[Step]] = []
    for ln in lines:
        ln = _BULLET.sub("", ln).strip()
        # sentences, and "..., then ..." / "...; ..." inside one sentence
        for p in re.split(r"(?<=[.!?])\s+|;\s+|,?\s+then\s+", ln):
            p = p.strip().rstrip(".!").strip()
            if len(p) <= 3 or _INVISIBLE.match(p):
                continue
            # "Meanwhile, mince the garlic" can happen alongside the previous step
            m = _ANY_ORDER.match(p)
            if m:
                p = p[m.end():]
            p = p[:1].upper() + p[1:]
            step = Step(0, p, description=p, repeatable=bool(_REPEATABLE.search(p)))
            if m and groups:
                groups[-1].append(step)
            else:
                groups.append([step])
    if not groups:
        raise ValueError("could not find any steps in the recipe text")
    return StepGraph.from_groups(name, groups, source="heuristic")


_ANY_ORDER = re.compile(r"^(meanwhile|in the meantime|at the same time|while (that|it|this) "
                        r"(cooks|heats|boils|bakes|rests))\s*,?\s*", re.I)
