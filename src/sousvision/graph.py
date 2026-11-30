"""Recipe step graph.

A recipe is a DAG of steps. An edge (a, b) means step a must start before step b.
A step with several predecessors needs all of them (AND semantics), which matches
the EgoPER task graphs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Step:
    id: int
    name: str
    description: str = ""
    ingredients: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    repeatable: bool = False  # e.g. "stir" can legitimately happen many times
    # recovery knowledge, filled once at parse time (LLM or editor), looked up live
    if_skipped: str = ""      # what goes wrong without it, e.g. "the pasta tastes flat"
    fix: str = ""             # workaround once it is too late to just do it
    fixable_until: int | None = None  # step id after which it cannot simply be done late

    def prompt_text(self) -> str:
        """Text used to match this step against video frames."""
        return self.description or self.name


@dataclass
class StepGraph:
    name: str
    steps: list[Step]
    edges: list[tuple[int, int]]
    source: str = "manual"  # manual | llm | heuristic | egoper

    def __post_init__(self) -> None:
        self.edges = [tuple(e) for e in self.edges]  # JSON gives lists
        self._by_id = {s.id: s for s in self.steps}
        self.validate()

    # ---------- structure ----------
    @property
    def ids(self) -> list[int]:
        return [s.id for s in self.steps]

    def step(self, step_id: int) -> Step:
        return self._by_id[step_id]

    def predecessors(self, step_id: int) -> set[int]:
        return {a for a, b in self.edges if b == step_id}

    def successors(self, step_id: int) -> set[int]:
        return {b for a, b in self.edges if a == step_id}

    def ancestors(self, step_id: int) -> set[int]:
        seen: set[int] = set()
        stack = list(self.predecessors(step_id))
        while stack:
            s = stack.pop()
            if s not in seen:
                seen.add(s)
                stack.extend(self.predecessors(s))
        return seen

    def descendants(self, step_id: int) -> set[int]:
        seen: set[int] = set()
        stack = list(self.successors(step_id))
        while stack:
            s = stack.pop()
            if s not in seen:
                seen.add(s)
                stack.extend(self.successors(s))
        return seen

    def validate(self) -> None:
        ids = set(self.ids)
        if len(ids) != len(self.steps):
            raise ValueError(f"{self.name}: duplicate step ids")
        for a, b in self.edges:
            if a not in ids or b not in ids:
                raise ValueError(f"{self.name}: edge ({a}, {b}) uses an unknown step")
            if a == b:
                raise ValueError(f"{self.name}: self loop on step {a}")
        self.topological_order()  # raises on cycles

    def topological_order(self) -> list[int]:
        indeg = {i: 0 for i in self.ids}
        for _, b in self.edges:
            indeg[b] += 1
        ready = sorted(i for i, d in indeg.items() if d == 0)
        order: list[int] = []
        while ready:
            n = ready.pop(0)
            order.append(n)
            for m in sorted(self.successors(n)):
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
            ready.sort()
        if len(order) != len(self.steps):
            raise ValueError(f"{self.name}: step graph has a cycle")
        return order

    def is_valid_order(self, order: list[int]) -> bool:
        pos = {s: i for i, s in enumerate(order)}
        return all(pos[a] < pos[b] for a, b in self.edges if a in pos and b in pos)

    def all_topological_orders(self, limit: int = 5000) -> list[list[int]]:
        """Every valid order (capped). Small recipes only; used by the omission metric."""
        out: list[list[int]] = []

        def rec(path: list[int], done: set[int]) -> None:
            if len(out) >= limit:
                return
            if len(path) == len(self.steps):
                out.append(list(path))
                return
            for s in self.ids:
                if s not in done and self.predecessors(s) <= done:
                    path.append(s)
                    done.add(s)
                    rec(path, done)
                    path.pop()
                    done.remove(s)

        rec([], set())
        return out

    # ---------- io ----------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "source": self.source,
            "steps": [asdict(s) for s in self.steps],
            "edges": [list(e) for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StepGraph":
        return cls(
            name=d["name"],
            # ignore unknown keys (LLM output and hand written files often add some)
            steps=[Step(**{k: v for k, v in s.items() if k in Step.__dataclass_fields__})
                   for s in d["steps"]],
            edges=[tuple(e) for e in d.get("edges", [])],
            source=d.get("source", "manual"),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "StepGraph":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_groups(cls, name: str, groups: list[list[Step]], source: str = "manual") -> "StepGraph":
        """Ordered groups of steps. Steps inside a group can happen in any order;
        every step of a group must start before any step of the next group.
        This is how a cook describes order when editing a recipe ("these three
        can be done in any order"). Step ids are renumbered 1..n in order."""
        steps, gids, sid = [], [], 1
        for group in groups:
            ids = []
            for s in group:
                # ids are renumbered, so a fixable_until pointing at old ids is dropped
                steps.append(Step(sid, s.name, s.description, list(s.ingredients),
                                  list(s.tools), s.repeatable, s.if_skipped, s.fix))
                ids.append(sid)
                sid += 1
            if ids:
                gids.append(ids)
        edges = [(a, b) for g1, g2 in zip(gids, gids[1:]) for a in g1 for b in g2]
        return cls(name=name, steps=steps, edges=edges, source=source)

    def any_order_flags(self) -> list[bool]:
        """For editing: True when a step need not wait for the step listed before it."""
        return [i > 0 and self.steps[i - 1].id not in self.ancestors(s.id)
                for i, s in enumerate(self.steps)]

    @classmethod
    def linear(cls, name: str, step_names: list[str], source: str = "heuristic") -> "StepGraph":
        steps = [Step(id=i + 1, name=n) for i, n in enumerate(step_names)]
        edges = [(i, i + 1) for i in range(1, len(steps))]
        return cls(name=name, steps=steps, edges=edges, source=source)
