import numpy as np

from sousvision.graph import Step, StepGraph
from sousvision.tracker import TrackerConfig

# Fixed settings for rule tests (the untuned Nov 30 values, new knobs off). The
# hand written tick sequences assume a 2 tick window, so the tests pin these
# instead of following TrackerConfig defaults, which tune.py changes.
RULES = TrackerConfig(ema_alpha=0.6, enter_threshold=0.35, min_consecutive=2,
                      anomaly_threshold=0.8, anomaly_window=3, violation_min_prob=0.6,
                      skip_prob_per_step=0.0, soft_done_prob=0.0, max_skip_alert=0)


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
