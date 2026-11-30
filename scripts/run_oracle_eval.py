"""Oracle upper bound: run the tracker on ground truth step sequences.

    python scripts/run_oracle_eval.py --root data/EgoPER --task tea --split test --noise 0.1

Each video becomes one hot rows at `--fps` from the annotation (action -1,
additions, maps to background 0), optionally corrupted, and goes through the
same `evaluate.run_video` and `evaluate.summarize` as the vision runs. With
`--noise 0` this measures what the graph rules can do with perfect recognition;
the noise sweep shows how fast that degrades.

Noise: every step segment (action > 0) is corrupted with probability p, by one
of, uniformly:
  delete   its frames become background
  replace  its frames become a random other step
  insert   a short burst (3 to 8 s) of a random other step inside it

Noise p > 0 runs --seeds seeds (default 5) and pools them; see run_oracle_seeds.
Writes results/oracle_<task>_noise<p>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper import metrics as M  # noqa: E402
from sousvision.egoper.data import EgoPER, VideoAnnotation  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, run_video, summarize  # noqa: E402
from sousvision.graph import StepGraph  # noqa: E402
from sousvision.scorer import OracleScorer  # noqa: E402
from sousvision.tracker import TrackerConfig  # noqa: E402


def gt_label_sequence(ann: VideoAnnotation, fps: float) -> np.ndarray:
    lab = ann.frame_actions(fps).copy()
    lab[lab < 0] = 0
    return lab


def corrupt(labels: np.ndarray, ann: VideoAnnotation, fps: float, steps: list[int],
            p: float, rng: np.random.Generator) -> np.ndarray:
    out = labels.copy()
    if p <= 0:
        return out
    for s in ann.segments:
        if s.action <= 0:
            continue
        a, b = int(s.start * fps), min(int(s.end * fps), len(out))
        if b <= a or rng.random() >= p:
            continue
        others = [x for x in steps if x != s.action] or steps
        kind = rng.integers(3)
        if kind == 0:      # delete
            out[a:b] = 0
        elif kind == 1:    # replace
            out[a:b] = rng.choice(others)
        else:              # insert a short burst
            w = min(b - a, int(rng.integers(3, 9) * fps) or 1)
            c = a + int(rng.integers(0, b - a - w + 1))
            out[c:c + w] = rng.choice(others)
    return out


def one_hot(labels: np.ndarray, label_order: list[int]) -> np.ndarray:
    idx = {lab: i for i, lab in enumerate(label_order)}
    rows = np.zeros((len(labels), len(label_order)))
    rows[np.arange(len(labels)), [idx.get(int(x), 0) for x in labels]] = 1.0
    return rows


def oracle_per_video(ds: EgoPER, split: str, noise: float, seed: int, cfg: EvalConfig,
                     tracker_cfg: TrackerConfig | None, graph: StepGraph) -> list[dict]:
    scorer = OracleScorer(graph)
    rng = np.random.default_rng(seed)
    out = []
    for vid in ds.split(split):
        ann = ds.annotations[vid]
        lab = corrupt(gt_label_sequence(ann, cfg.fps), ann, cfg.fps, graph.ids, noise, rng)
        out.append(run_video(graph, scorer, one_hot(lab, scorer.labels), ann, cfg,
                             tracker_cfg, None, ds.gt_omitted(vid)))
    return out


def run_oracle(ds: EgoPER, split: str, noise: float = 0.0, seed: int = 0,
               cfg: EvalConfig | None = None, tracker_cfg: TrackerConfig | None = None,
               graph: StepGraph | None = None) -> dict:
    cfg = cfg or EvalConfig()
    graph = graph or ds.task_graph()
    res = summarize(oracle_per_video(ds, split, noise, seed, cfg, tracker_cfg, graph), ds, graph, cfg)
    res["system"] = {"name": f"oracle (noise {noise:g})", "kind": "oracle",
                     "noise": noise, "seeds": [seed], "split": split}
    return res


SEED_SD_KEYS = [("egoper", "EDA_sweep"), ("egoper", "EDA_balanced_sweep"), ("egoper", "micro_AUC"),
                ("live", "alert_f1"), ("live", "false_alerts_per_10min"), ("live", "step_frame_acc")]


def run_oracle_seeds(ds: EgoPER, split: str, noise: float, seeds: list[int],
                     cfg: EvalConfig | None = None, tracker_cfg: TrackerConfig | None = None,
                     graph: StepGraph | None = None, n_boot: int = 1000) -> dict:
    """Several noise seeds in one result.

    Count based metrics (EDA variants, alert P/R/F1, per type) pool the counts of
    every seed per video, and AUC pools the frames, so the video bootstrap CIs
    still resample the 35 videos (not video x seed). Other metrics are the mean
    over seeds; `seed_sd` gives the spread of the main ones across seeds.
    """
    cfg = cfg or EvalConfig()
    graph = graph or ds.task_graph()
    if noise == 0 or len(seeds) == 1:  # no randomness, or nothing to pool
        return run_oracle(ds, split, noise, seeds[0], cfg, tracker_cfg, graph)
    pvs = [oracle_per_video(ds, split, noise, s, cfg, tracker_cfg, graph) for s in seeds]
    runs = [summarize(pv, ds, graph, cfg) for pv in pvs]
    res = json.loads(json.dumps(runs[0], default=float))
    for sec in ("egoper", "live"):
        for k, v in runs[0][sec].items():
            if isinstance(v, (int, float)):
                res[sec][k] = float(np.nanmean([r[sec][k] for r in runs]))
    res["seed_sd"] = {f"{sec}.{k}": float(np.nanstd([r[sec][k] for r in runs]))
                      for sec, k in SEED_SD_KEYS}

    nv = len(runs[0]["per_video"])
    sweep = np.stack([np.sum([r["per_video"][i]["eda_counts_sweep"] for r in runs], 0)
                      for i in range(nv)])
    thr = np.stack([np.sum([r["per_video"][i]["eda_counts_thr"] for r in runs], 0) for i in range(nv)])
    ac = np.stack([np.sum([r["per_video"][i]["alert_counts"] for r in runs], 0) for i in range(nv)])
    scores = [np.concatenate([pv[i]["score"] for pv in pvs]) for i in range(nv)]
    errs = [np.concatenate([pv[i]["gt_errors"][: len(pv[i]["score"])] for pv in pvs]).astype(int)
            for i in range(nv)]

    def stat(f):
        return f(np.arange(nv)), M.video_bootstrap(f, nv, n_boot)

    def auc(idx):
        from sklearn.metrics import roc_auc_score
        y = np.concatenate([errs[i] for i in idx])
        return float("nan") if y.min() == y.max() else float(
            roc_auc_score(y, np.concatenate([scores[i] for i in idx])))

    e, lv = res["egoper"], res["live"]
    e["EDA_sweep"], e["EDA_sweep_ci95"] = stat(
        lambda i: float(np.nanmean(M.eda_from_counts(sweep[i].sum(0)))))
    e["EDA_balanced_sweep"], e["EDA_balanced_sweep_ci95"] = stat(
        lambda i: float(np.nanmean(M.balanced_eda_from_counts(sweep[i].sum(0)))))
    e["EDA_balanced"], e["EDA_balanced_ci95"] = stat(
        lambda i: float(M.balanced_eda_from_counts(thr[i].sum(0))))
    e["EDA_thr"] = float(M.eda_from_counts(thr.sum(0)))
    e["micro_AUC"], e["micro_AUC_ci95"] = stat(auc)
    tp, fp, fn = ac.sum(0)
    lv["alert_precision"] = tp / (tp + fp) if tp + fp else float("nan")
    lv["alert_recall"] = tp / (tp + fn) if tp + fn else float("nan")
    lv["alert_f1"], lv["alert_f1_ci95"] = stat(lambda i: float(M.alert_f1_from_counts(ac[i].sum(0))))
    pooled = M.micro_auc(scores, errs)
    res["roc"] = {"fpr": pooled["fpr"], "tpr": pooled["tpr"]}

    for part in ("segment_detection", "alert_recall"):
        keys = ("detected", "total") if part == "segment_detection" else ("hit", "total")
        merged = {}
        for r in runs:
            for t, d in r["per_type"][part].items():
                m = merged.setdefault(t, {keys[0]: 0, "total": 0})
                m[keys[0]] += d[keys[0]]
                m["total"] += d["total"]
        for d in merged.values():
            d["rate"] = d[keys[0]] / d["total"] if d["total"] else float("nan")
        res["per_type"][part] = merged

    for i, v in enumerate(res["per_video"]):
        v["eda_counts_sweep"] = sweep[i].tolist()
        v["eda_counts_thr"] = thr[i].tolist()
        v["alert_counts"] = ac[i].tolist()
    res["system"] = {"name": f"oracle (noise {noise:g})", "kind": "oracle", "noise": noise,
                     "seeds": list(seeds), "split": split}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="tea")
    ap.add_argument("--split", default="test")
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0])
    ap.add_argument("--seeds", type=int, default=5, help="noise seeds 0..n-1 (noise 0 runs once)")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    for p in args.noise:
        res = run_oracle_seeds(ds, args.split, p, list(range(args.seeds)), EvalConfig(fps=args.fps))
        out = Path(args.out_dir) / f"oracle_{args.task}_noise{p:g}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, default=float))
        e, lv = res["egoper"], res["live"]
        print(f"noise {p:g} ({len(res['system']['seeds'])} seeds): balanced EDA "
              f"{e['EDA_balanced_sweep']:.3f} AUC {e['micro_AUC']:.3f} alert F1 {lv['alert_f1']:.3f} "
              f"step acc {lv['step_frame_acc']:.3f} -> {out}")


if __name__ == "__main__":
    main()
