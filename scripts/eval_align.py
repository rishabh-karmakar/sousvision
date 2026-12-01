"""Causal graph alignment error detector (GTG2Vid idea, online) on EgoPER.

    python scripts/eval_align.py --task all
    python scripts/eval_align.py --task all --artifacts ../sousvision/artifacts --results ../sousvision/results

Per task (VideoCLIP 1 fps features and GTG2Vid's official splits, prepared by
scripts/eval_error_text.py under artifacts/error_text/):

1. step classifier (logistic regression, 3 s causal pooling, C by grouped CV) on
   training + validation videos, all normal. Out of fold probabilities for those
   videos, and test probabilities from the model fit on all of them;
2. `align.decode` (lag 3 s) for each theta in the grid, segment scores for each
   cue weighting, and the threshold as quantile q of held out normal segment
   scores. Duration statistics come from the training folds only;
3. selection: theta, cue weights and q are picked leave one task out, i.e. for
   each task the setting with the best mean error F1@0.5 on the OTHER tasks'
   test sets. The task's own test set is used once, for reporting. The best
   setting on the task's own test set is also stored, labelled as a ceiling;
4. full SousVision metrics through evaluate.summarize, plus ablations (single
   cues, no retroactive painting).

Writes results/align_<task>.json and results/align_summary.md. Probabilities are
cached in artifacts/align/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sousvision.align import (AlignConfig, AlignGraph, AlignMonitor, DurationModel,  # noqa: E402
                              SegmentConfig, decode, flag_segments, segment_scores)
from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper import metrics as M  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, error_intervals, summarize  # noqa: E402

TASKS = ["tea", "quesadilla", "oatmeal", "pinwheels", "coffee"]
THETAS = [0.2, 0.1, 0.05]
WEIGHTS = {  # name: (w_miss, w_drop, w_dur)
    "miss+drop+dur": (1.0, 1.0, 0.15), "miss+drop": (1.0, 1.0, 0.0), "miss+dur": (1.0, 0.0, 0.15),
    "miss": (1.0, 0.0, 0.0), "drop": (0.0, 1.0, 0.0), "dur": (0.0, 0.0, 1.0)}
QUANTILES = [0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
LAG = 3
PUBLISHED_GTG = {"quesadilla": 31.5, "oatmeal": 47.4, "pinwheels": 23.3, "coffee": 18.6, "tea": 44.2}


# ---------------------------------------------------------------- data and probabilities
def load_videos(ds: EgoPER, emb: Path, vids: list[str]):
    out = []
    for v in vids:
        f = emb / f"{v}.npy"
        if not f.exists():
            continue
        e = np.load(f).astype(np.float32)
        ann = ds.annotations[v]
        y = ann.frame_actions(1.0)
        y[ann.frame_errors(1.0)] = -1
        n = min(len(e), len(y))
        out.append((v, e[:n], y[:n]))
    return out


def probabilities(task: str, art: Path, folds: int, window: int) -> dict:
    cache = art / "align" / f"{task}_probs.npz"
    ds = EgoPER(art / "error_text" / "root", task)
    labels = [0] + ds.task_graph().ids
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k].item() if z[k].dtype == object else z[k] for k in z.files} | {"ds": ds, "labels": labels}
    emb = art / "error_text" / "videoclip_1fps" / task
    normal = load_videos(ds, emb, ds.split("training") + ds.split("validation"))
    test = load_videos(ds, emb, ds.split("test"))
    fold = np.arange(len(normal)) % folds
    best = None
    for C in (1.0, 10.0):
        oof, hit, tot = {}, 0, 0
        for k in range(folds):
            tr = [normal[i] for i in range(len(normal)) if fold[i] != k]
            clf = ClassifierScorer.fit(labels, [x[1] for x in tr], [x[2] for x in tr], window=window, C=C,
                                       with_anomaly=False)
            for i in np.flatnonzero(fold == k):
                v, e, y = normal[i]
                p = clf.probs_batch(e)
                oof[v] = p
                g = np.array(labels)[p.argmax(1)]
                hit += int((g[y > 0] == y[y > 0]).sum())
                tot += int((y > 0).sum())
        if best is None or hit / tot > best[1]:
            best = (C, hit / tot, oof)
    C, cv_acc, oof = best
    clf = ClassifierScorer.fit(labels, [x[1] for x in normal], [x[2] for x in normal], window=window, C=C,
                               with_anomaly=False)
    out = {"C": C, "cv_acc": cv_acc, "oof": oof, "test": {v: clf.probs_batch(e) for v, e, _ in test},
           "fold": {normal[i][0]: int(fold[i]) for i in range(len(normal))}}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{k: np.array(v, dtype=object) if isinstance(v, dict) else v for k, v in out.items()})
    return out | {"ds": ds, "labels": labels}


def gt_labels(ds: EgoPER, vid: str, n: int) -> np.ndarray:
    return ds.annotations[vid].frame_actions(1.0)[:n]


# ---------------------------------------------------------------- grid
def run_grid(task: str, D: dict) -> dict:
    ds, labels = D["ds"], D["labels"]
    graph = ds.task_graph()
    folds = sorted(set(D["fold"].values()))
    dur_fold = {k: DurationModel.fit([gt_labels(ds, v, len(p)) for v, p in D["oof"].items()
                                      if D["fold"][v] != k]) for k in folds}
    dur_all = DurationModel.fit([gt_labels(ds, v, len(p)) for v, p in D["oof"].items()])
    gte = {v: ds.annotations[v].frame_errors(1.0)[:len(p)] for v, p in D["test"].items()}
    grid, decoded = {}, {}
    for theta in THETAS:
        ag = AlignGraph(graph, AlignConfig(theta=theta, switch=1.0, enter=1.0, lag=LAG))
        dec_n = {v: decode(ag, p) for v, p in D["oof"].items()}
        dec_t = {v: decode(ag, p) for v, p in D["test"].items()}
        decoded[theta] = dec_t
        for wname, w in WEIGHTS.items():
            sc = SegmentConfig(*w)
            norm_scores = np.concatenate([[s["score"] for s in segment_scores(
                dec_n[v], p, labels, dur_fold[D["fold"][v]], sc)] for v, p in D["oof"].items()])
            segs_t = {v: segment_scores(dec_t[v], p, labels, dur_all, sc) for v, p in D["test"].items()}
            for q in QUANTILES:
                thr = float(np.quantile(norm_scores, q))
                counts = []
                for v, p in D["test"].items():
                    fl, _ = flag_segments(segs_t[v], len(p), thr)
                    counts.append(M.ed_segment_counts(gte[v], fl))
                f = M.ed_f1_from_counts(np.sum(counts, 0))
                grid[f"{theta}|{wname}|{q}"] = {"theta": theta, "weights": wname, "q": q, "threshold": thr,
                                                 "ED_F1@0.5": f["mean"], "ED_N": f["normal"], "ED_E": f["error"]}
    return {"grid": grid, "dur_all": dur_all}


# ---------------------------------------------------------------- full metrics for one setting
def full_eval(task: str, D: dict, setting: dict, dur: DurationModel, retro: bool = True) -> dict:
    ds, labels = D["ds"], D["labels"]
    graph = ds.task_graph()
    ag = AlignGraph(graph, AlignConfig(theta=setting["theta"], switch=1.0, enter=1.0, lag=LAG))
    sc = SegmentConfig(*WEIGHTS[setting["weights"]])
    thr = setting["threshold"]
    per_video = []
    for v, p in D["test"].items():
        ann = ds.annotations[v]
        t0 = time.perf_counter()
        dec = decode(ag, p)
        ms = (time.perf_counter() - t0) * 1000 / max(len(p), 1)
        segs = segment_scores(dec, p, labels, dur, sc)
        flags, _ = flag_segments(segs, len(p), thr)
        # alert times from the live monitor (the code the app runs)
        mon = AlignMonitor(graph, {"align": ag.cfg.to_dict(), "segment": sc.to_dict(), "threshold": thr,
                                   "durations": {"mu": {str(k): v for k, v in dur.mu.items()},
                                                 "sd": {str(k): v for k, v in dur.sd.items()}}})
        alerts = [e.t for t_, row in enumerate(p) for e in mon.update(float(t_), row)]
        alerts += [e.t for e in mon.finalize()]
        score = np.zeros(len(p))
        for sg in segs:  # monotone map of the segment score, 0.5 at the threshold
            score[sg["start"]:sg["end"]] = 1 / (1 + np.exp(-4 * (sg["score"] - thr)))
        if not retro:  # strictly causal frames: only from the alert onwards
            score = np.where(score >= 0.5, 0.0, score)
            for sg in segs:
                if sg["score"] >= thr:
                    a = [x for x in alerts if sg["start"] <= x < sg["end"] + LAG + sc.min_len + 1]
                    score[int(a[0]) if a else sg["end"]: sg["end"]] = 1.0
        gt_a = ann.frame_actions(1.0)
        n = min(len(p), len(gt_a))
        fg = gt_a[:n] > 0
        per_video.append({
            "video_id": v, "n_frames": n, "gt_actions": gt_a[:n], "gt_errors": ann.frame_errors(1.0)[:n],
            "score": score[:n], "pred_labels": dec["steps"][:n],
            "pred_steps": {int(s) for s in np.unique(dec["steps"]) if s > 0},
            "alerts": [a for a in alerts if a < n], "error_intervals": error_intervals(ann, graph, ds.gt_omitted(v)),
            "step_acc": float((dec["steps"][:n][fg] == gt_a[:n][fg]).mean()) if fg.any() else float("nan"),
            "gate": {"escalation_rate": 0.0}, "decide_ms": [ms] * n, "events": []})
    res = summarize(per_video, ds, graph, EvalConfig())
    res["live"]["escalation_rate"] = float("nan")
    return res


def loto(task: str, grids: dict[str, dict]) -> dict:
    """Setting with the best mean ED F1 over the other tasks' test sets."""
    others = [t for t in grids if t != task]
    keys = list(grids[task]["grid"])
    mean = {k: float(np.mean([grids[t]["grid"][k]["ED_F1@0.5"] for t in others])) for k in keys}
    k = max(keys, key=mean.get)
    return dict(grids[task]["grid"][k], key=k, others_mean=mean[k])


def best_own(task: str, grids: dict, weights: str | None = None) -> dict:
    g = {k: v for k, v in grids[task]["grid"].items() if weights is None or v["weights"] == weights}
    k = max(g, key=lambda x: g[x]["ED_F1@0.5"])
    return dict(g[k], key=k)


def loto_restricted(task: str, grids: dict, weights: str) -> dict:
    sub = {t: {"grid": {k: v for k, v in grids[t]["grid"].items() if v["weights"] == weights}} for t in grids}
    return loto(task, sub)


# ---------------------------------------------------------------- summary
def baseline_numbers(results: Path, task: str) -> dict:
    out = {}
    f = results / f"error_text_{task}.json"
    if f.exists():
        r = json.loads(f.read_text())
        runs = r.get("runs", {})
        for name, label in (("graph_only", "graph only (tracker)"),
                            ("baseline_classifier_uncal", "classifier (tracker)")):
            if isinstance(runs.get(name), dict) and "ED_F1@0.5_mean" in runs[name]:
                out[label] = runs[name]
    f = results / f"gtg2vid_{task}.json"
    if f.exists():
        e = json.loads(f.read_text())
        out["GTG2Vid (our run, offline)"] = {"ED_F1@0.5_mean": e["egoper"]["ED_F1@0.5"],
                                             "EDA_balanced_sweep": e["egoper"]["EDA_balanced_sweep"],
                                             "alert_f1": e["live"]["alert_f1"],
                                             "false_alerts_per_10min": e["live"]["false_alerts_per_10min"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--artifacts", default=str(REPO / "artifacts"))
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--window", type=int, default=3)
    args = ap.parse_args()
    art, results = Path(args.artifacts), Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    tasks = TASKS if args.task == "all" else args.task.split(",")

    data, grids = {}, {}
    for t in tasks:
        t0 = time.time()
        data[t] = probabilities(t, art, args.folds, args.window)
        grids[t] = run_grid(t, data[t])
        print(f"[{t}] C={data[t]['C']} cv step acc {data[t]['cv_acc']:.3f}; grid {len(grids[t]['grid'])} "
              f"settings in {time.time() - t0:.0f}s", flush=True)

    rows = []
    for t in tasks:
        dur = grids[t]["dur_all"]
        chosen = loto(t, grids) if len(tasks) > 1 else best_own(t, grids)
        res = full_eval(t, data[t], chosen, dur)
        out = {"task": t, "selection": "leave one task out" if len(tasks) > 1 else "own test (ceiling only)",
               "chosen": chosen, "classifier_C": data[t]["C"], "classifier_cv_step_acc": data[t]["cv_acc"],
               "lag_s": LAG, "result": res,
               "ceiling_own_test": best_own(t, grids),
               "ablations": {}, "grid": grids[t]["grid"]}
        res_strict = full_eval(t, data[t], chosen, dur, retro=False)
        out["ablations"]["no_retro_painting"] = {"ED_F1@0.5": res_strict["egoper"]["ED_F1@0.5"],
                                                 "EDA_balanced_sweep": res_strict["egoper"]["EDA_balanced_sweep"]}
        if len(tasks) > 1:
            for w in ("miss", "drop", "dur", "miss+drop"):
                s = loto_restricted(t, grids, w)
                out["ablations"][f"only_{w}"] = {"ED_F1@0.5": grids[t]["grid"][s["key"]]["ED_F1@0.5"],
                                                 "setting": s["key"]}
        (results / f"align_{t}.json").write_text(json.dumps(out, indent=1, default=_json))
        e, lv = res["egoper"], res["live"]
        base = baseline_numbers(results, t)
        rows.append((t, chosen, e, lv, out, base))
        print(f"[{t}] chosen {chosen['key']}: ED F1@0.5 {e['ED_F1@0.5'] * 100:.1f} "
              f"(N {e['ED_F1@0.5_normal'] * 100:.1f} / E {e['ED_F1@0.5_error'] * 100:.1f}), balanced EDA "
              f"{e['EDA_balanced_sweep'] * 100:.1f}, AUC {e['micro_AUC'] * 100:.1f}, alert F1 {lv['alert_f1']:.2f}, "
              f"FA/10min {lv['false_alerts_per_10min']:.1f}", flush=True)
    if len(tasks) > 1:
        write_summary(results / "align_summary.md", rows)


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, DurationModel):
        return o.to_dict()
    return str(o)


def _f(x, scale=100.0, fmt=".1f"):
    return "n/a" if x is None or x != x else format(x * scale, fmt)


def write_summary(path: Path, rows) -> None:
    L = ["# Causal graph alignment error detector (EgoPER, test)", "",
         "Generated by `scripts/eval_align.py --task all`. VideoCLIP 1 fps features, GTG2Vid's official "
         "splits, logistic regression step classifier (3 s causal pooling) trained on normal videos. "
         f"Decisions are causal with a {LAG} s lag; flagged segments are painted from their start, the "
         "same convention as the tracker's frame_predictions (the strictly causal variant is in the "
         "ablation table). Threshold = quantile of held out normal segment scores; theta, cue weights "
         "and the quantile are chosen leave one task out (best mean error F1 on the other four tasks' "
         "test sets). GTG2Vid is offline (whole video) at 10 fps.", "",
         "## Error F1@0.5 (N / E / mean)", "",
         "| task | chosen (theta, cues, q) | ours N / E / mean [95% CI] | graph only (tracker) | GTG2Vid our run | "
         "GTG2Vid paper | ceiling (own test pick) |", "|---|---|---|---|---|---|---|"]
    means = {"ours": [], "graph": [], "gtg": [], "ceil": []}
    for t, ch, e, lv, out, base in rows:
        g = base.get("graph only (tracker)", {}).get("ED_F1@0.5_mean")
        gg = base.get("GTG2Vid (our run, offline)", {}).get("ED_F1@0.5_mean")
        ci = e.get("ED_F1@0.5_ci95") or [float("nan")] * 2
        L.append(f"| {t} | {ch['theta']}, {ch['weights']}, {ch['q']} | {_f(e['ED_F1@0.5_normal'])} / "
                 f"{_f(e['ED_F1@0.5_error'])} / **{_f(e['ED_F1@0.5'])}** [{_f(ci[0])}, {_f(ci[1])}] | "
                 f"{_f(g)} | {_f(gg)} | {PUBLISHED_GTG.get(t, 'n/a')} | {_f(out['ceiling_own_test']['ED_F1@0.5'])} |")
        means["ours"].append(e["ED_F1@0.5"])
        means["graph"].append(g if g is not None else np.nan)
        means["gtg"].append(gg if gg is not None else np.nan)
        means["ceil"].append(out["ceiling_own_test"]["ED_F1@0.5"])
    L.append(f"| **mean** | | **{_f(np.mean(means['ours']))}** | {_f(np.nanmean(means['graph']))} | "
             f"{_f(np.nanmean(means['gtg']))} | {np.mean(list(PUBLISHED_GTG.values())):.1f} | "
             f"{_f(np.mean(means['ceil']))} |")
    L += ["", "## Other metrics (chosen setting)", "",
          "| task | balanced EDA sweep | EDA sweep | micro AUC | omission IoU / acc | alert P / R / F1 | "
          "false alerts / 10 min | median delay s | step acc | decode ms / frame |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t, ch, e, lv, out, base in rows:
        L.append(f"| {t} | {_f(e['EDA_balanced_sweep'])} | {_f(e['EDA_sweep'])} | {_f(e['micro_AUC'])} | "
                 f"{e['omission_IoU']:.2f} / {e['omission_acc']:.2f} | {lv['alert_precision']:.2f} / "
                 f"{lv['alert_recall']:.2f} / {lv['alert_f1']:.2f} | {lv['false_alerts_per_10min']:.1f} | "
                 f"{lv['detection_delay_s_median']:.1f} | {lv['step_frame_acc']:.2f} | {lv['decide_ms_p50']:.2f} |")
    L += ["", "## Ablations (error F1@0.5 mean, same leave one task out protocol)", "",
          "| task | full | no retroactive painting | only miss | only drop | only duration | miss+drop |",
          "|---|---|---|---|---|---|---|"]
    for t, ch, e, lv, out, base in rows:
        a = out["ablations"]
        L.append(f"| {t} | {_f(e['ED_F1@0.5'])} | {_f(a['no_retro_painting']['ED_F1@0.5'])} | "
                 f"{_f(a['only_miss']['ED_F1@0.5'])} | {_f(a['only_drop']['ED_F1@0.5'])} | "
                 f"{_f(a['only_dur']['ED_F1@0.5'])} | {_f(a['only_miss+drop']['ED_F1@0.5'])} |")
    L += ["", "Cues: miss = 1 - mean probability of the step the graph expects; drop = share of frames "
          "the aligner explains as errors; duration = |z| of log duration against normal instances of "
          "the step. Ceiling = best grid setting picked on the task's own test set (optimistic, not a "
          "result).", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
