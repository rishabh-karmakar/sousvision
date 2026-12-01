"""Offline evaluation on EgoPER from cached frame embeddings.

Runs the same SousVision pipeline as the live app, one tick per embedding, and
reports EgoPER metrics (EDA, micro AUC, omission IoU/acc) plus live metrics
(alert precision/recall/F1, detection delay, false alerts per 10 min, step
recognition accuracy, escalation rate, decide latency).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..gate import ConfidenceGate, GateConfig
from ..graph import StepGraph
from ..pipeline import SousVision
from ..tracker import EventType, TrackerConfig
from . import metrics as M
from .data import EgoPER, VideoAnnotation


@dataclass
class EvalConfig:
    fps: float = 1.0
    use_graph: bool = True        # ablation: False = no graph rules, anomaly score only
    use_anomaly: bool = True      # ablation: False = graph rules only
    error_threshold: float = 0.5  # frame score threshold for EDA
    alert_tolerance_s: float = 10.0


def error_intervals(ann: VideoAnnotation, graph: StepGraph | None = None,
                    omitted: set[int] | None = None) -> list[tuple[float, float]]:
    """Ground truth error intervals for alert matching.

    EgoPER marks omissions only as missing steps, with no time. An omission
    becomes visible when the first step that depends on it starts, so we use
    that segment as its interval.
    """
    out = [(s.start, s.end) for s in ann.segments if s.is_error]
    for s in sorted(omitted or ()):
        later = graph.descendants(s) if graph else set()
        reveal = next((seg for seg in ann.segments if seg.action in later), None)
        if reveal is not None:
            out.append((reveal.start, reveal.end))
    return sorted(set(out))


def run_video(graph: StepGraph, scorer, embs: np.ndarray, ann: VideoAnnotation,
              cfg: EvalConfig, tracker_cfg: TrackerConfig | None = None,
              gate_cfg: GateConfig | None = None, gt_omitted: set[int] | None = None,
              aligner=None) -> dict:
    """aligner: optional align.AlignMonitor; its anomaly alerts count as alerts."""
    gate = ConfidenceGate(gate_cfg)
    sv = SousVision(graph, scorer, tracker_cfg=tracker_cfg, gate=gate, recovery=False, aligner=aligner)
    n = len(embs)
    anomaly = np.zeros(n)
    decide_ms = []
    for i in range(n):
        t0 = time.perf_counter()
        r = sv.process_embedding(embs[i], t=i / cfg.fps)
        decide_ms.append((time.perf_counter() - t0) * 1000)
        if cfg.use_anomaly and r.anomaly is not None:
            anomaly[i] = r.anomaly
    sv.finalize(n / cfg.fps)

    pred_labels, graph_err = sv.tracker.frame_predictions(cfg.fps, n)
    score = np.zeros(n)
    if cfg.use_graph:
        score = np.maximum(score, graph_err.astype(float))
    if cfg.use_anomaly:
        score = np.maximum(score, anomaly)

    gt_actions = ann.frame_actions(cfg.fps)
    gt_errors = ann.frame_errors(cfg.fps)
    m = min(n, len(gt_actions))

    graph_alert_types = {EventType.SKIPPED, EventType.REPEATED, EventType.OUT_OF_ORDER}
    alerts = [e.t for e in sv.tracker.events
              if (cfg.use_graph and e.type in graph_alert_types)
              or (cfg.use_anomaly and e.type is EventType.ANOMALY)]
    fg = gt_actions[:m] > 0
    return {
        "video_id": ann.video_id,
        "n_frames": m,
        "gt_actions": gt_actions[:m],
        "gt_errors": gt_errors[:m],
        "score": score[:m],
        "pred_labels": pred_labels[:m],
        "pred_steps": sv.tracker.predicted_steps(),
        "alerts": alerts,
        "error_intervals": error_intervals(ann, graph, gt_omitted),
        "step_acc": float((pred_labels[:m][fg] == gt_actions[:m][fg]).mean()) if fg.any() else float("nan"),
        "gate": gate.stats(),
        "decide_ms": decide_ms,
        "events": [e.to_dict() for e in sv.tracker.events],
    }


def evaluate(ds: EgoPER, scorer, emb_dir: str | Path, split: str = "test",
             cfg: EvalConfig | None = None, tracker_cfg: TrackerConfig | None = None,
             gate_cfg: GateConfig | None = None, graph: StepGraph | None = None) -> dict:
    cfg = cfg or EvalConfig()
    graph = graph or ds.task_graph()
    emb_dir = Path(emb_dir)
    per_video = []
    for vid in ds.split(split):
        f = emb_dir / f"{vid}.npy"
        if not f.exists():
            print(f"[eval] missing embeddings for {vid}, skipping")
            continue
        per_video.append(run_video(graph, scorer, np.load(f), ds.annotations[vid], cfg,
                                   tracker_cfg, gate_cfg, ds.gt_omitted(vid)))
    if not per_video:
        raise RuntimeError(f"no embeddings found in {emb_dir}")
    return summarize(per_video, ds, graph, cfg)


def summarize(per_video: list[dict], ds: EgoPER, graph: StepGraph, cfg: EvalConfig) -> dict:
    thr = cfg.error_threshold
    eda_rows = [(v["gt_actions"], v["gt_errors"], v["score"] >= thr) for v in per_video]
    per_video_eda = [M.eda([r]) for r in eda_rows]
    auc = M.micro_auc([v["score"] for v in per_video], [v["gt_errors"] for v in per_video])

    om = [M.omission_iou_acc(set(graph.ids), v["pred_steps"], ds.gt_omitted(v["video_id"]))
          for v in per_video]
    alert = M.AlertMatch()
    total_s = 0.0
    for v in per_video:
        a = M.match_alerts(v["alerts"], v["error_intervals"], cfg.alert_tolerance_s)
        alert.tp, alert.fp, alert.fn = alert.tp + a.tp, alert.fp + a.fp, alert.fn + a.fn
        alert.delays += a.delays
        total_s += v["n_frames"] / cfg.fps
    decide = np.concatenate([v["decide_ms"] for v in per_video])
    esc = np.mean([v["gate"]["escalation_rate"] for v in per_video])
    extra = official_style_stats(per_video, ds, graph, cfg)
    # GTG2Vid's error detection score: segmental F1@0.5 on normal / error frames
    ed_counts = np.stack([M.ed_segment_counts(v["gt_errors"], v["score"] >= thr) for v in per_video])
    ed = M.ed_f1_from_counts(ed_counts.sum(0))
    ed_ci = M.video_bootstrap(lambda i: M.ed_f1_from_counts(ed_counts[i].sum(0))["mean"],
                              len(per_video))
    extra["egoper"].update({"ED_F1@0.5": float(ed["mean"]), "ED_F1@0.5_ci95": list(ed_ci),
                            "ED_F1@0.5_normal": float(ed["normal"]),
                            "ED_F1@0.5_error": float(ed["error"])})

    return {
        "task": ds.task,
        "n_videos": len(per_video),
        "config": vars(cfg),
        "egoper": {
            "EDA": M.eda(eda_rows),
            "EDA_ci95": M.bootstrap_ci(per_video_eda),
            "micro_AUC": auc["auc"],
            "omission_IoU": float(np.mean([o[0] for o in om])),
            "omission_acc": float(np.mean([o[1] for o in om])),
            **extra["egoper"],
        },
        "live": {
            "alert_precision": alert.precision,
            "alert_recall": alert.recall,
            "alert_f1": alert.f1,
            "detection_delay_s_median": float(np.median(alert.delays)) if alert.delays else float("nan"),
            "share_flagged_within_10s": (float(np.mean(np.array(alert.delays) <= 10))
                                         if alert.delays else float("nan")),
            "false_alerts_per_10min": M.false_alerts_per_10min(alert.fp, total_s),
            "step_frame_acc": float(np.nanmean([v["step_acc"] for v in per_video])),
            "escalation_rate": float(esc),
            "decide_ms_p50": float(np.percentile(decide, 50)),
            "decide_ms_p95": float(np.percentile(decide, 95)),
            **extra["live"],
        },
        "per_type": extra["per_type"],
        "roc": {"fpr": auc["fpr"], "tpr": auc["tpr"]},
        "per_video": [{"video_id": v["video_id"], "EDA": e, "step_acc": v["step_acc"],
                       "n_alerts": len(v["alerts"]), "events": v["events"], **pv}
                      for v, e, pv in zip(per_video, per_video_eda, extra["per_video"])],
    }


def typed_error_intervals(ann: VideoAnnotation, type_names: dict[int, str], graph: StepGraph | None,
                          omitted: set[int] | None) -> list[tuple[float, float, str]]:
    """error_intervals with a type name each, in the same sorted order."""
    typed: dict[tuple[float, float], str] = {}
    for s in ann.segments:
        if s.is_error:
            typed.setdefault((s.start, s.end), type_names.get(s.action_type, f"type{s.action_type}"))
    for s in sorted(omitted or ()):
        later = graph.descendants(s) if graph else set()
        reveal = next((seg for seg in ann.segments if seg.action in later), None)
        if reveal is not None:
            typed.setdefault((reveal.start, reveal.end), "Omission")
    return [(a, b, typed[(a, b)]) for a, b in error_intervals(ann, graph, omitted)]


def _matched_flags(alert_times: list[float], intervals: list[tuple[float, float, str]],
                   tol: float) -> list[bool]:
    """Same greedy rule as metrics.match_alerts; True where the interval was hit."""
    used = [False] * len(intervals)
    for t in sorted(alert_times):
        for j, (a, b, _) in enumerate(intervals):
            if not used[j] and a <= t <= b + tol:
                used[j] = True
                break
    return used


def official_style_stats(per_video: list[dict], ds: EgoPER, graph: StepGraph,
                         cfg: EvalConfig, n_boot: int = 1000) -> dict:
    """Threshold swept and balanced EDA (official EgoPER style), video bootstrap CIs
    for EDA, AUC and alert F1, per error type detection, and per video counts that
    make_results_table.py uses for paired tests."""
    thr = cfg.error_threshold
    type_names = {v: k.replace("Error_", "") for k, v in ds.actiontype2idx.items() if v > 0}
    sweep, c05, ac = [], [], []
    type_seg = {}    # type -> [flagged, total] at thr, over error segments
    type_alert = {}  # type -> [hit, total] over alert intervals
    for v in per_video:
        ga, ge, sc = v["gt_actions"], v["gt_errors"], v["score"]
        sweep.append(M.sweep_counts(ga, ge, sc))
        c05.append(M.eda_split_counts(ga, ge, sc >= thr))
        a = M.match_alerts(v["alerts"], v["error_intervals"], cfg.alert_tolerance_s)
        ac.append((a.tp, a.fp, a.fn))
        ann = ds.annotations[v["video_id"]]
        for s in ann.segments:
            if not s.is_error:
                continue
            name = type_names.get(s.action_type, f"type{s.action_type}")
            lo, hi = int(s.start * cfg.fps), min(int(s.end * cfg.fps), len(sc))
            row = type_seg.setdefault(name, [0, 0])
            row[0] += int(hi > lo and bool(np.any(sc[lo:hi] >= thr)))
            row[1] += 1
        ivs = typed_error_intervals(ann, type_names, graph, ds.gt_omitted(v["video_id"]))
        for (_, _, name), hit in zip(ivs, _matched_flags(v["alerts"], ivs, cfg.alert_tolerance_s)):
            row = type_alert.setdefault(name, [0, 0])
            row[0] += int(hit)
            row[1] += 1
    sweep, c05, ac = np.stack(sweep), np.stack(c05), np.array(ac)
    nv = len(per_video)

    def eda_sweep(idx):
        return float(np.nanmean(M.eda_from_counts(sweep[idx].sum(0))))

    def bal_sweep(idx):
        return float(np.nanmean(M.balanced_eda_from_counts(sweep[idx].sum(0))))

    def bal05(idx):
        return float(M.balanced_eda_from_counts(c05[idx].sum(0)))

    def f1(idx):
        return float(M.alert_f1_from_counts(ac[idx].sum(0)))

    from sklearn.metrics import roc_auc_score

    scores = [np.asarray(v["score"], float) for v in per_video]
    errs = [np.asarray(v["gt_errors"][: len(v["score"])], int) for v in per_video]

    def auc(idx):
        y = np.concatenate([errs[i] for i in idx])
        if y.min() == y.max():
            return float("nan")
        return float(roc_auc_score(y, np.concatenate([scores[i] for i in idx])))

    return {
        "egoper": {
            "EDA_thr": float(M.eda_from_counts(c05.sum(0))),
            "EDA_sweep": eda_sweep(np.arange(nv)),
            "EDA_sweep_ci95": M.video_bootstrap(eda_sweep, nv, n_boot),
            "EDA_balanced": bal05(np.arange(nv)),
            "EDA_balanced_ci95": M.video_bootstrap(bal05, nv, n_boot),
            "EDA_balanced_sweep": bal_sweep(np.arange(nv)),
            "EDA_balanced_sweep_ci95": M.video_bootstrap(bal_sweep, nv, n_boot),
            "error_segment_recall": float(c05[:, 0].sum() / max(c05[:, 1].sum(), 1)),
            "normal_segment_acc": float(c05[:, 2].sum() / max(c05[:, 3].sum(), 1)),
            "micro_AUC_ci95": M.video_bootstrap(auc, nv, max(200, n_boot // 2)),
        },
        "live": {
            "alert_f1_ci95": M.video_bootstrap(f1, nv, n_boot),
        },
        "per_type": {
            "segment_detection": {k: {"detected": a, "total": b, "rate": a / b if b else float("nan")}
                                  for k, (a, b) in sorted(type_seg.items())},
            "alert_recall": {k: {"hit": a, "total": b, "rate": a / b if b else float("nan")}
                             for k, (a, b) in sorted(type_alert.items())},
        },
        "per_video": [{"eda_counts_thr": c05[i].tolist(), "eda_counts_sweep": sweep[i].tolist(),
                       "alert_counts": ac[i].tolist()} for i in range(nv)],
    }
