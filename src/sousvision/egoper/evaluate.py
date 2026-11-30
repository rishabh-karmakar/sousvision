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
              gate_cfg: GateConfig | None = None, gt_omitted: set[int] | None = None) -> dict:
    gate = ConfidenceGate(gate_cfg)
    sv = SousVision(graph, scorer, tracker_cfg=tracker_cfg, gate=gate, recovery=False)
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
        },
        "roc": {"fpr": auc["fpr"], "tpr": auc["tpr"]},
        "per_video": [{"video_id": v["video_id"], "EDA": e, "step_acc": v["step_acc"],
                       "n_alerts": len(v["alerts"]), "events": v["events"]}
                      for v, e in zip(per_video, per_video_eda)],
    }
