"""Error detection metrics.

The first three follow the EgoPER paper and official code (reimplemented here,
not copied; that repo ships no license):

* EDA, error detection accuracy: for every ground truth segment, a prediction is
  correct when "any predicted error frame inside the segment" equals "the segment
  is an error". Pooled over all segments of all videos.
* Micro frame wise AUC: ROC over every frame of every video. EgoPER sweeps a
  model threshold; we compute the ROC from a continuous frame score, which is the
  same curve when the score is the thresholded quantity.
* Omission IoU and accuracy: predicted omitted = graph steps never predicted;
  ground truth omitted = graph steps never annotated. (EgoPER also searches the
  closest topological order, but that order always holds every node, so the set
  is the same.)

The rest are ours, for the live setting: detection delay, false alerts per
10 minutes, and per type precision and recall on alert events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


# ---------------- EgoPER metrics ----------------
def eda_counts(gt_actions: np.ndarray, gt_errors: np.ndarray, pred_errors: np.ndarray) -> tuple[int, int]:
    """(correct, total) over ground truth segments of one video.

    Segments are runs of constant gt action label, as in the official code.
    """
    n = min(len(gt_actions), len(gt_errors), len(pred_errors))
    if n == 0:
        return 0, 0
    correct = total = 0
    start = 0
    for i in range(1, n + 1):
        if i == n or gt_actions[i] != gt_actions[start]:
            seg_gt = bool(gt_errors[start])
            seg_pred = bool(np.any(pred_errors[start:i]))
            correct += int(seg_gt == seg_pred)
            total += 1
            start = i
    return correct, total


def eda(videos: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """videos: list of (gt_actions, gt_errors, pred_errors) per video."""
    c = t = 0
    for ga, ge, pe in videos:
        ci, ti = eda_counts(ga, ge, pe)
        c, t = c + ci, t + ti
    return c / t if t else float("nan")


def micro_auc(scores: list[np.ndarray], gt_errors: list[np.ndarray]) -> dict:
    s = np.concatenate([x[: min(len(x), len(y))] for x, y in zip(scores, gt_errors)])
    y = np.concatenate([y[: min(len(x), len(y))] for x, y in zip(scores, gt_errors)]).astype(int)
    if y.min() == y.max():
        return {"auc": float("nan"), "fpr": [], "tpr": [], "thresholds": []}
    fpr, tpr, thr = roc_curve(y, s)
    return {"auc": float(roc_auc_score(y, s)), "fpr": fpr.tolist(), "tpr": tpr.tolist(),
            "thresholds": thr.tolist()}


def omission_iou_acc(all_steps: set[int], predicted_steps: set[int], gt_omitted: set[int]) -> tuple[float, float]:
    pred_omitted = set(all_steps) - set(predicted_steps)
    union = pred_omitted | gt_omitted
    inter = pred_omitted & gt_omitted
    iou = 1.0 if not union else len(inter) / len(union)
    acc = 1.0 if not gt_omitted else len(inter) / len(gt_omitted)
    return iou, acc


# ---------------- live alert metrics ----------------
@dataclass
class AlertMatch:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    delays: list[float] = None  # seconds from the error onset to the alert

    def __post_init__(self):
        if self.delays is None:
            self.delays = []

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p == p and r == r and (p + r) else float("nan")


def match_alerts(alert_times: list[float], error_intervals: list[tuple[float, float]],
                 tolerance_s: float = 10.0) -> AlertMatch:
    """Greedy match of alerts to ground truth error intervals.

    An alert counts for an interval when it fires between the interval start and
    `tolerance_s` after its end. Each interval is matched once.
    """
    m = AlertMatch()
    used = [False] * len(error_intervals)
    for t in sorted(alert_times):
        hit = None
        for j, (a, b) in enumerate(error_intervals):
            if not used[j] and a <= t <= b + tolerance_s:
                hit = j
                break
        if hit is None:
            m.fp += 1
        else:
            used[hit] = True
            m.tp += 1
            m.delays.append(t - error_intervals[hit][0])
    m.fn += used.count(False)
    return m


def false_alerts_per_10min(n_false: int, total_seconds: float) -> float:
    return n_false / (total_seconds / 600.0) if total_seconds > 0 else float("nan")


def bootstrap_ci(per_video_values: list[float], n: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    v = np.asarray([x for x in per_video_values if x == x], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
