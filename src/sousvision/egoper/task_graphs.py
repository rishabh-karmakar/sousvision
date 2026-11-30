"""EgoPER task graphs.

Edges copied from the official EgoPER evaluation code (metric_vis.py,
`omission_detection`, github.com/robert80203/EgoPER_official, commit 7740723).
Node 0 is a virtual start (it is also the background label) and node `last`
is a virtual end. Real steps are 1 .. last-1 and match the action ids in
annotation.json.

The dataset download (Sep 2025 update) also ships task_graph.txt. If it
disagrees with these edges, trust the file and update this table.
"""

from __future__ import annotations

EGOPER_TASKS = ["coffee", "oatmeal", "pinwheels", "quesadilla", "tea"]

TASK_GRAPHS: dict[str, dict] = {
    "tea": {
        "edges": [(0, 1), (1, 2), (2, 4), (4, 5), (5, 6), (0, 3), (3, 6), (6, 7), (7, 8),
                  (8, 9), (9, 10), (10, 11)],
        "N": 12,
        "last": 11,
    },
    "quesadilla": {
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (6, 7), (7, 8),
                  (8, 9)],
        "N": 10,
        "last": 9,
    },
    "oatmeal": {
        # from task_graph.txt in the download; the metric_vis.py copy had steps
        # 9 to 13 misnumbered (bananas before the second microwave run)
        "edges": [(0, 1), (0, 2), (1, 4), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),
                  (8, 12), (12, 13), (13, 14), (14, 15), (15, 10), (10, 11), (15, 9),
                  (9, 16), (11, 16)],
        "N": 17,
        "last": 16,
    },
    "pinwheels": {
        "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 12), (12, 8),
                  (8, 9), (9, 10), (10, 11), (11, 13), (13, 14)],
        "N": 15,
        "last": 14,
    },
    "coffee": {
        "edges": [(0, 1), (1, 2), (2, 13), (0, 5), (5, 13), (0, 6), (6, 7), (7, 8), (8, 12),
                  (0, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 3),
                  (3, 4), (4, 16)],
        "N": 17,
        "last": 16,
    },
}


def step_ids(task: str) -> list[int]:
    g = TASK_GRAPHS[task]
    return list(range(1, g["last"]))


def step_edges(task: str) -> list[tuple[int, int]]:
    """Edges between real steps only (virtual start and end removed)."""
    g = TASK_GRAPHS[task]
    return [(a, b) for a, b in g["edges"] if a != 0 and b != g["last"]]
