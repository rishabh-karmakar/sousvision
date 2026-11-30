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


# ---------------- official style sweep, balanced EDA, video bootstrap ----------------
# The official EgoPER evaluation reports EDA as the mean of the pooled strict EDA
# over a sweep of 41 thresholds, not at one operating point. We mirror that on
# our [0, 1] frame score. Pooled EDA is dominated by normal segments (about 85%
# on tea), so a silent system scores high; balanced EDA (mean of error segment
# and normal segment accuracy) puts a constant predictor at 50.
SWEEP_THRESHOLDS = np.linspace(0.0, 1.0, 41)


def eda_split_counts(gt_actions: np.ndarray, gt_errors: np.ndarray,
                     pred_errors: np.ndarray) -> np.ndarray:
    """[error correct, error total, normal correct, normal total] over gt segments."""
    n = min(len(gt_actions), len(gt_errors), len(pred_errors))
    out = np.zeros(4, dtype=np.int64)
    start = 0
    for i in range(1, n + 1):
        if i == n or gt_actions[i] != gt_actions[start] or gt_errors[i] != gt_errors[start]:
            err = bool(gt_errors[start])
            flagged = bool(np.any(pred_errors[start:i]))
            if err:
                out[0] += int(flagged); out[1] += 1
            else:
                out[2] += int(not flagged); out[3] += 1
            start = i
    return out


def eda_from_counts(c: np.ndarray) -> float:
    """Pooled EDA from summed split counts (last axis of length 4)."""
    c = np.asarray(c)
    tot = c[..., 1] + c[..., 3]
    return np.where(tot > 0, (c[..., 0] + c[..., 2]) / np.maximum(tot, 1), np.nan)


def balanced_eda_from_counts(c: np.ndarray) -> float:
    c = np.asarray(c, dtype=float)
    err = np.where(c[..., 1] > 0, c[..., 0] / np.maximum(c[..., 1], 1), np.nan)
    norm = np.where(c[..., 3] > 0, c[..., 2] / np.maximum(c[..., 3], 1), np.nan)
    return np.nanmean(np.stack([err, norm]), axis=0)


def sweep_counts(gt_actions: np.ndarray, gt_errors: np.ndarray, score: np.ndarray,
                 thresholds: np.ndarray = SWEEP_THRESHOLDS) -> np.ndarray:
    """(n_thresholds, 4) split counts, prediction = score >= threshold."""
    n = min(len(gt_actions), len(gt_errors), len(score))
    if n == 0:
        return np.zeros((len(thresholds), 4), dtype=np.int64)
    ga, ge, sc = np.asarray(gt_actions[:n]), np.asarray(gt_errors[:n], bool), np.asarray(score[:n], float)
    change = np.flatnonzero((ga[1:] != ga[:-1]) | (ge[1:] != ge[:-1])) + 1
    starts = np.concatenate([[0], change])
    seg_max = np.maximum.reduceat(sc, starts)       # max score per gt segment
    seg_err = ge[starts]
    flagged = seg_max[None, :] >= np.asarray(thresholds)[:, None]
    return np.stack([(flagged & seg_err).sum(1), np.full(len(thresholds), seg_err.sum()),
                     (~flagged & ~seg_err).sum(1), np.full(len(thresholds), (~seg_err).sum())],
                    axis=1).astype(np.int64)


def video_bootstrap(stat, n_videos: int, n: int = 1000, alpha: float = 0.05,
                    seed: int = 0) -> tuple[float, float]:
    """CI of stat(indices) when whole videos are resampled with replacement."""
    if n_videos == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n_videos, n_videos)) for _ in range(n)], dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap(stat_a, stat_b, n_videos: int, n: int = 2000, seed: int = 0) -> dict:
    """Difference stat_a - stat_b over the same resampled videos.

    stat_x(indices) -> float. Returns the observed difference, its 95% CI and a
    two sided bootstrap p value (share of resamples on the other side of 0).
    """
    idx = np.arange(n_videos)
    obs = float(stat_a(idx) - stat_b(idx))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        s = rng.integers(0, n_videos, n_videos)
        d.append(stat_a(s) - stat_b(s))
    d = np.array(d, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return {"diff": obs, "ci95": [float("nan")] * 2, "p": float("nan")}
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"diff": obs, "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "p": float(min(1.0, p))}


def alert_f1_from_counts(c: np.ndarray) -> float:
    """c: (..., 3) of tp, fp, fn. F1 is 0 when there are no true positives."""
    c = np.asarray(c, dtype=float)
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


# ---------------------------------------------------------------- GTG2Vid error detection F1
# GTG2Vid (Lee & Elhamifar, ICCV 2025, Table 3) scores error detection (ED) as the
# segmental F1@0.5 of action segmentation (Lea et al.), applied to frame-wise
# normal / error labels: F1 for normal segments (N.), for error segments (E.), and
# their mean (reported as F1@.5). Their tea row: EgoPED 36.3 / 34.0 / 35.1,
# GTG2Vid 51.5 / 37.0 / 44.2. Reimplemented from the paper's description.

def label_runs(x: np.ndarray) -> list[tuple[int, int, int]]:
    """Contiguous runs of a 1-D label array as (label, start, end), end exclusive."""
    x = np.asarray(x)
    if len(x) == 0:
        return []
    cut = np.flatnonzero(x[1:] != x[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(x)]
    return [(int(x[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def segmental_counts(gt: np.ndarray, pred: np.ndarray, label: int,
                     overlap: float = 0.5) -> tuple[int, int, int]:
    """(tp, fp, fn) for one class: a predicted segment is a true positive when its
    best IoU with a not yet matched ground truth segment of the same class is at
    least `overlap` (Lea et al. 2017, as in the MS-TCN evaluation code)."""
    g = [(s, e) for lab, s, e in label_runs(gt) if lab == label]
    p = [(s, e) for lab, s, e in label_runs(pred) if lab == label]
    hit = np.zeros(len(g), dtype=bool)
    tp = fp = 0
    for ps, pe in p:
        if not g:
            fp += 1
            continue
        iou = np.array([max(0, min(pe, ge) - max(ps, gs)) / (max(pe, ge) - min(ps, gs))
                        for gs, ge in g])
        j = int(iou.argmax())
        if iou[j] >= overlap and not hit[j]:
            tp += 1
            hit[j] = True
        else:
            fp += 1
    return tp, fp, int(len(g) - hit.sum())


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0


def ed_segment_counts(gt_errors: np.ndarray, pred_errors: np.ndarray,
                      overlap: float = 0.5) -> np.ndarray:
    """(2, 3): rows normal, error; columns tp, fp, fn. Sum over videos, then F1."""
    gt = np.asarray(gt_errors, dtype=int)
    pr = np.asarray(pred_errors, dtype=int)[: len(gt)]
    return np.array([segmental_counts(gt, pr, 0, overlap), segmental_counts(gt, pr, 1, overlap)])


def ed_f1_from_counts(c: np.ndarray) -> dict:
    n, e = _f1(*c[0]), _f1(*c[1])
    return {"normal": n, "error": e, "mean": (n + e) / 2}
