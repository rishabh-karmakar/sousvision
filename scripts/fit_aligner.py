"""Calibrate the graph alignment error detector for a live step classifier.

    python scripts/fit_aligner.py --task tea --classifier artifacts/classifiers/tea.joblib \
        --emb-dir artifacts/embeddings/siglip-base/tea --root data/EgoPER --eval-test

Writes <classifier>.align.json, which the app loads next to the classifier
(app/server.py: aligner_file). Calibration uses normal videos only: training +
validation videos are split into folds, a classifier with the same window and C
as --classifier is refit on the other folds, and the threshold is the quantile
of the held out segment scores. The default setting (theta 0.2, cues
miss + duration, quantile 0.9) is the one scripts/eval_align.py picked leave one
task out on 4 of 5 EgoPER tasks (VideoCLIP); it is not tuned on this
recogniser's test set.

--eval-test then runs the full live pipeline (SousVision, the same code the app
runs) on the test split with and without the aligner and reports alert
metrics, plus error F1@0.5 from the aligner's segment flags.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sousvision.align import (AlignConfig, AlignMonitor, DurationModel, SegmentConfig,  # noqa: E402
                              decode, fit_bundle, flag_segments, segment_scores)
from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper import metrics as M  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, run_video, summarize  # noqa: E402

WEIGHTS = {"miss+drop+dur": (1.0, 1.0, 0.15), "miss+drop": (1.0, 1.0, 0.0), "miss+dur": (1.0, 0.0, 0.15),
           "miss": (1.0, 0.0, 0.0), "drop": (0.0, 1.0, 0.0), "dur": (0.0, 0.0, 1.0)}


def load_videos(ds: EgoPER, emb: Path, vids: list[str]):
    out = []
    for v in vids:
        f = emb / f"{v}.npy"
        if f.exists():
            e = np.load(f).astype(np.float32)
            ann = ds.annotations[v]
            y = ann.frame_actions(1.0)
            y[ann.frame_errors(1.0)] = -1
            n = min(len(e), len(y))
            out.append((v, e[:n], y[:n]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="tea")
    ap.add_argument("--root", default=str(REPO / "data" / "EgoPER"))
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--classifier", required=True, help="the live classifier (.joblib)")
    ap.add_argument("--out", default=None, help="default: <classifier>.align.json")
    ap.add_argument("--theta", type=float, default=0.2)
    ap.add_argument("--weights", default="miss+dur", choices=list(WEIGHTS))
    ap.add_argument("--quantile", type=float, default=None,
                    help="fixed quantile; default: the lowest one meeting --fa-budget on normal videos")
    ap.add_argument("--fa-budget", type=float, default=2.0,
                    help="aligner alerts per 10 min allowed on held out normal videos")
    ap.add_argument("--lag", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--results", default=str(REPO / "results"))
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    graph = ds.task_graph()
    labels = [0] + graph.ids
    live = ClassifierScorer.load(args.classifier)
    assert live.labels == labels, "classifier labels do not match the task graph"
    normal = load_videos(ds, Path(args.emb_dir), ds.split("training") + ds.split("validation"))
    fold = [i % args.folds for i in range(len(normal))]
    t0 = time.time()
    oof = [None] * len(normal)
    for k in range(args.folds):
        tr = [normal[i] for i in range(len(normal)) if fold[i] != k]
        clf = ClassifierScorer.fit(labels, [x[1] for x in tr], [x[2] for x in tr], window=live.window,
                                   C=float(live.clf.C), with_anomaly=False)
        for i in range(len(normal)):
            if fold[i] == k:
                oof[i] = clf.probs_batch(normal[i][1])
    gt = [ds.annotations[v].frame_actions(1.0)[:len(e)] for v, e, _ in normal]
    acfg = AlignConfig(theta=args.theta, switch=1.0, enter=1.0, lag=args.lag)
    scfg = SegmentConfig(*WEIGHTS[args.weights])
    candidates = [args.quantile] if args.quantile is not None else [0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
    sweep = []
    for q in candidates:
        bundle = fit_bundle(graph, oof, gt, acfg, scfg, q, fold)
        rate = normal_alert_rate(graph, bundle, oof, gt, fold)
        sweep.append({"quantile": q, "threshold": bundle["threshold"], "normal_cv_alerts_per_10min": rate})
        print(f"  quantile {q}: threshold {bundle['threshold']:.3f}, {rate:.1f} alerts / 10 min on normal videos")
        if args.quantile is not None or rate <= args.fa_budget:
            break
    bundle["normal_cv_alerts_per_10min"] = rate
    bundle.update({"task": args.task, "weights": args.weights, "classifier": Path(args.classifier).name,
                   "emb_dir": str(args.emb_dir), "fa_budget_per_10min": args.fa_budget, "quantile_sweep": sweep,
                   "calibrated_on": f"training + validation (normal) videos, {args.folds} fold out of fold "
                   "probabilities"})
    out = Path(args.out) if args.out else Path(args.classifier).with_suffix(".align.json")
    out.write_text(json.dumps(bundle, indent=1))
    print(f"[{args.task}] threshold {bundle['threshold']:.3f} from {bundle['n_normal_segments']} normal segments "
          f"({len(normal)} videos); held out normal videos: {bundle['normal_cv_alerts_per_10min']:.1f} aligner "
          f"alerts per 10 min; saved {out} ({time.time() - t0:.0f}s)")

    if args.eval_test:
        evaluate_test(args, ds, graph, labels, bundle)


def normal_alert_rate(graph, bundle, oof, gt, fold) -> float:
    """Replay held out normal videos through the live monitor (durations from the
    other folds): aligner alerts per 10 minutes."""
    n_alerts, secs = 0, 0.0
    for i, p in enumerate(oof):
        b = dict(bundle, durations=_dur_dict(DurationModel.fit([g for g, f in zip(gt, fold) if f != fold[i]])))
        mon = AlignMonitor(graph, b)
        for t, row in enumerate(p):
            n_alerts += len(mon.update(float(t), row))
        n_alerts += len(mon.finalize())
        secs += len(p)
    return n_alerts / (secs / 600)


def _dur_dict(d: DurationModel) -> dict:
    return {"mu": {str(k): v for k, v in d.mu.items()}, "sd": {str(k): v for k, v in d.sd.items()}}


def evaluate_test(args, ds, graph, labels, bundle) -> None:
    test = load_videos(ds, Path(args.emb_dir), ds.split("test"))
    cfg = EvalConfig()
    out = {"task": args.task, "classifier": bundle["classifier"], "bundle": {k: v for k, v in bundle.items()
                                                                             if k != "durations"}}
    for name, use in (("tracker", False), ("tracker + aligner", True)):
        per_video = []
        for v, e, _ in test:
            scorer = ClassifierScorer.load(args.classifier)
            mon = AlignMonitor(graph, bundle) if use else None
            per_video.append(run_video(graph, scorer, e, ds.annotations[v], cfg, None, None,
                                       ds.gt_omitted(v), aligner=mon))
        res = summarize(per_video, ds, graph, cfg)
        lv = res["live"]
        out[name] = {"alert_precision": lv["alert_precision"], "alert_recall": lv["alert_recall"],
                     "alert_f1": lv["alert_f1"], "alert_f1_ci95": lv["alert_f1_ci95"],
                     "false_alerts_per_10min": lv["false_alerts_per_10min"],
                     "detection_delay_s_median": lv["detection_delay_s_median"],
                     "decide_ms_p50": lv["decide_ms_p50"], "decide_ms_p95": lv["decide_ms_p95"],
                     "ED_F1@0.5_tracker_frames": res["egoper"]["ED_F1@0.5"],
                     "alert_recall_per_type": {k: v["rate"] for k, v in res["per_type"]["alert_recall"].items()}}
        print(f"[{args.task}] {name}: alert P/R/F1 {lv['alert_precision']:.2f} / {lv['alert_recall']:.2f} / "
              f"{lv['alert_f1']:.2f}, false alerts/10 min {lv['false_alerts_per_10min']:.1f}, decide p50/p95 "
              f"{lv['decide_ms_p50']:.2f} / {lv['decide_ms_p95']:.2f} ms")
    # error F1 from the aligner's own segment flags (offline painting of causal decisions)
    live = ClassifierScorer.load(args.classifier)
    mon = AlignMonitor(graph, bundle)
    c = 0
    for v, e, _ in test:
        p = live.probs_batch(e)
        segs = segment_scores(decode(mon.ag, p), p, labels, mon.dur, mon.seg_cfg)
        flags, _ = flag_segments(segs, len(p), mon.threshold)
        c = c + M.ed_segment_counts(ds.annotations[v].frame_errors(1.0)[:len(p)], flags)
    f = M.ed_f1_from_counts(c)
    out["aligner_ED_F1@0.5"] = f
    print(f"[{args.task}] aligner segment flags: error F1@0.5 N {f['normal'] * 100:.1f} / E {f['error'] * 100:.1f} "
          f"/ mean {f['mean'] * 100:.1f}")
    res_dir = Path(args.results)
    res_dir.mkdir(parents=True, exist_ok=True)
    path = res_dir / f"aligner_live_{args.task}_{Path(args.classifier).stem}.json"
    path.write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
