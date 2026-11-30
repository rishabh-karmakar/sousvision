"""Trivial baselines in the same JSON format as run_egoper_eval.py.

    python scripts/run_baselines.py --root data/EgoPER --task tea --split test

* never alert: frame score 0 everywhere, no alerts, no omissions predicted.
* fixed time: one alert at t seconds into every video (no alert if the video
  is shorter), frame score 1 on that frame only. Recent work on online mistake
  detection warns that this rule can beat real systems under some protocols,
  so it is reported next to them.
* flag everything: frame score 1 everywhere, no alerts. It only shows where
  EDA and AUC sit for a constant predictor.

Choosing t. The protocol says pick t on validation, but EgoPER tea training and
validation hold only normal videos, so alert F1 is undefined there. We report
two variants instead:
  fixed time (LOO)       t picked by alert F1 on the other 34 test videos,
                         one held out video at a time (no leakage per video)
  fixed time (test best) t picked on all test videos; an optimistic ceiling
                         for this baseline, not a fair number
Writes results/baseline_<task>_<name>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper import metrics as M  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, error_intervals, summarize  # noqa: E402
from sousvision.graph import StepGraph  # noqa: E402


def video_record(ds: EgoPER, vid: str, graph: StepGraph, cfg: EvalConfig,
                 score: np.ndarray | None = None, alerts: list[float] | None = None) -> dict:
    ann = ds.annotations[vid]
    gt_actions = ann.frame_actions(cfg.fps)
    n = len(gt_actions)
    return {
        "video_id": vid,
        "n_frames": n,
        "gt_actions": gt_actions,
        "gt_errors": ann.frame_errors(cfg.fps),
        "score": np.zeros(n) if score is None else score[:n],
        "pred_labels": np.zeros(n, dtype=np.int64),
        "pred_steps": set(graph.ids),  # no omission predicted
        "alerts": list(alerts or []),
        "error_intervals": error_intervals(ann, graph, ds.gt_omitted(vid)),
        "step_acc": float("nan"),
        "gate": {"escalation_rate": 0.0},
        "decide_ms": [0.0],
        "events": [],
    }


def _count_table(records: list[dict], ts: np.ndarray, fps: float, tol: float) -> np.ndarray:
    """(n_videos, n_t, 3) of tp, fp, fn for a single alert at each t."""
    out = np.zeros((len(records), len(ts), 3), dtype=np.int64)
    for i, r in enumerate(records):
        dur = r["n_frames"] / fps
        for j, t in enumerate(ts):
            a = M.match_alerts([t] if t < dur else [], r["error_intervals"], tol)
            out[i, j] = (a.tp, a.fp, a.fn)
    return out


def _f1(c: np.ndarray) -> np.ndarray:
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def pick_fixed_times(records: list[dict], fps: float, tol: float, step_s: float = 1.0):
    """Returns (best t on all videos, per video leave one out t, grid, F1 curve)."""
    t_max = max(r["n_frames"] for r in records) / fps
    ts = np.arange(0.0, t_max + step_s, step_s)
    counts = _count_table(records, ts, fps, tol)
    total = counts.sum(0)
    f1_all = _f1(total)
    best = float(ts[int(np.argmax(f1_all))])
    loo = [float(ts[int(np.argmax(_f1(total - counts[i])))]) for i in range(len(records))]
    return best, loo, ts, f1_all


def fixed_time_records(base: list[dict], times: list[float], fps: float) -> list[dict]:
    out = []
    for r, t in zip(base, times):
        r = dict(r)
        n = r["n_frames"]
        score = np.zeros(n)
        k = int(t * fps)
        r["alerts"] = [t] if k < n else []
        if k < n:
            score[k] = 1.0
        r["score"] = score
        out.append(r)
    return out


def run_baselines(ds: EgoPER, split: str = "test", cfg: EvalConfig | None = None,
                  graph: StepGraph | None = None) -> dict[str, dict]:
    cfg = cfg or EvalConfig()
    graph = graph or ds.task_graph()
    base = [video_record(ds, v, graph, cfg) for v in ds.split(split)]
    results = {}

    res = summarize(base, ds, graph, cfg)
    res["system"] = {"name": "never alert", "kind": "baseline", "split": split}
    results["never_alert"] = res

    best, loo, ts, f1 = pick_fixed_times(base, cfg.fps, cfg.alert_tolerance_s)
    res = summarize(fixed_time_records(base, loo, cfg.fps), ds, graph, cfg)
    res["system"] = {"name": "fixed time (LOO t)", "kind": "baseline", "split": split,
                     "t_s_median": float(np.median(loo)), "t_s_min": min(loo), "t_s_max": max(loo),
                     "selection": "alert F1 on the other test videos, leave one video out"}
    results["fixed_time_loo"] = res

    res = summarize(fixed_time_records(base, [best] * len(base), cfg.fps), ds, graph, cfg)
    res["system"] = {"name": f"fixed time (test best t={best:g}s)", "kind": "baseline",
                     "split": split, "t_s": best, "optimistic": True,
                     "selection": "alert F1 on all test videos (leaks test labels)",
                     "f1_curve": {"t": ts.tolist(), "f1": f1.tolist()}}
    results["fixed_time_testbest"] = res

    flag_all = [dict(r, score=np.ones(r["n_frames"])) for r in base]
    res = summarize(flag_all, ds, graph, cfg)
    res["system"] = {"name": "flag every frame", "kind": "baseline", "split": split}
    results["flag_all"] = res
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="tea")
    ap.add_argument("--split", default="test")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    for name, res in run_baselines(ds, args.split, EvalConfig(fps=args.fps)).items():
        out = Path(args.out_dir) / f"baseline_{args.task}_{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, default=float))
        e, lv = res["egoper"], res["live"]
        print(f"{res['system']['name']}: EDA {e['EDA']:.3f} AUC {e['micro_AUC']:.3f} "
              f"alert F1 {lv['alert_f1']:.3f} FA/10min {lv['false_alerts_per_10min']:.2f} -> {out}")


if __name__ == "__main__":
    main()
