"""Synthetic EgoPER style data for smoke tests (no download, no GPU).

Writes annotation.json, split files and fake 1 fps embeddings in exactly the
layout the real scripts expect. Each step gets a random direction; frames are
that direction plus noise. Error videos include an omission, a repeated step
(EgoPER "addition") and a slip (frames pushed off the step's usual look).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..graph import Step, StepGraph
from .task_graphs import TASK_GRAPHS, step_edges, step_ids

ACTION_TYPES = {"Normal": 0, "Error_Slip": 1, "Error_Correction": 2,
                "Error_Modification": 3, "Error_Addition": 4}


def make_dataset(root: str | Path, emb_dir: str | Path, task: str = "quesadilla",
                 n_train: int = 8, n_test: int = 8, dim: int = 64, noise: float = 0.5,
                 seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    root, emb_dir = Path(root), Path(emb_dir)
    (root / task).mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)

    ids = step_ids(task)
    graph = StepGraph(task, [Step(i, f"step {i}") for i in ids], step_edges(task))
    orders = graph.all_topological_orders(limit=50)
    dirs = {lab: v / np.linalg.norm(v) for lab, v in
            ((lab, rng.normal(size=dim)) for lab in [0] + ids)}

    def frames(label: int, n: int, slip: bool = False) -> np.ndarray:
        base = dirs[label] * (0.4 if slip else 1.0)
        if slip:
            base = base + rng.normal(size=dim) / np.sqrt(dim) * 6
        x = base + rng.normal(size=(n, dim)) * noise / np.sqrt(dim) * 4
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    segments, splits = [], {"training": [], "validation": [], "test": []}
    for v in range(n_train + n_test):
        split = "training" if v < n_train else "test"
        vid = f"{task}_{v:03d}"
        order = list(orders[rng.integers(len(orders))])
        kind = "normal" if split == "training" or v % 4 == 0 else ["omit", "repeat", "slip"][v % 3]
        plan: list[tuple[int, int]] = []  # (label, action_type)
        if kind == "omit":
            order.pop(rng.integers(1, len(order) - 1))
        for i, s in enumerate(order):
            plan.append((s, 1 if kind == "slip" and i == len(order) // 2 else 0))
            if kind == "repeat" and i == len(order) // 2:
                plan.append((order[i - 1], 4))
        t, ts, acts, types, embs = 0, [], [], [], []
        for lab, typ in plan:
            gap = int(rng.integers(2, 5))
            ts.append([t, t + gap]); acts.append(0); types.append(0)
            embs.append(frames(0, gap)); t += gap
            dur = int(rng.integers(8, 16))
            ts.append([t, t + dur]); acts.append(lab); types.append(typ)
            embs.append(frames(lab, dur, slip=typ == 1)); t += dur
        np.save(emb_dir / f"{vid}.npy", np.concatenate(embs).astype(np.float16))
        segments.append({"video_id": vid, "labels": {
            "time_stamp": ts, "action": acts, "action_type": types,
            "error_description": ["" if x == 0 else "synthetic" for x in types]}})
        splits[split].append(vid)

    names = {"BG": 0, **{f"step_{i}": i for i in ids}}
    annot = {task: {"segments": segments, "action2idx": names, "actiontype2idx": ACTION_TYPES}}
    (root / "annotation.json").write_text(json.dumps(annot))
    for name, vids in splits.items():
        (root / task / f"{name}.txt").write_text("\n".join(vids))


def task_n_steps(task: str) -> int:
    return TASK_GRAPHS[task]["last"] - 1
