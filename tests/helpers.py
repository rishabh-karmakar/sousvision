import numpy as np

from sousvision.graph import Step, StepGraph


def chain_graph(n: int = 4, repeatable: tuple[int, ...] = ()) -> StepGraph:
    steps = [Step(i, f"step {i}", repeatable=i in repeatable) for i in range(1, n + 1)]
    return StepGraph("chain", steps, [(i, i + 1) for i in range(1, n)])


def probs_for(labels: list[int], label: int, p: float = 0.9) -> np.ndarray:
    out = np.full(len(labels), (1 - p) / (len(labels) - 1))
    out[labels.index(label)] = p
    return out


def run_sequence(tracker, sequence: list[int], fps: float = 1.0):
    """sequence: one label per tick (0 = background)."""
    events = []
    for i, lab in enumerate(sequence):
        events += tracker.update(i / fps, probs_for(tracker.labels, lab))
    events += tracker.finalize(len(sequence) / fps)
    return events
