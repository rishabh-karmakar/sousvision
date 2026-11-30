"""Evaluate the SousVision pipeline (step classifier + graph tracker) on CaptainCook4D.

Per task: fit `ClassifierScorer` (window 3, C 10) on the training videos (all
normal), run the same `SousVision` pipeline as the live app on every test video
with the classifier tracker preset, and report the EgoPER metrics plus alert
recall per CaptainCook4D error category (Order Error and Missing Step are the
ones the graph rules target).

    python scripts/run_captaincook_eval.py --root <GTG2Vid>/Dataset/CaptainCook4D \
        --features videoclip siglip
    -> results/captaincook_<task>_<features>[_official].json
    python scripts/run_captaincook_eval.py --table      # results/captaincook_table.md

Frame level metrics (EDA, AUC, ED F1@0.5) use GTG2Vid's 10 fps labels by default,
taken at 1 fps, so they follow the published protocol; `--labels official` uses
the official step times instead (see `sousvision.captaincook.data`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

# Small problems (a few thousand frames x 256-768 dims): many BLAS threads only
# fight each other (a logistic regression fit went from seconds to over 5 minutes
# while another job used the CPU). Set before numpy loads; override from the shell.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sousvision.captaincook import CAPTAINCOOK_TASKS, ERROR_CATEGORIES, CaptainCook4D, tagged_intervals  # noqa: E402
from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper import metrics as M  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, run_video, summarize  # noqa: E402
from sousvision.features import load_features  # noqa: E402
from sousvision.tracker import EventType  # noqa: E402

FEATURE_DIRS = {"videoclip": "videoclip", "siglip": "siglip-base"}
ALERT_TYPES = {EventType.SKIPPED.value, EventType.REPEATED.value, EventType.OUT_OF_ORDER.value,
               EventType.ANOMALY.value}
MISSING = "Missing Step"

# GTG2Vid (ICCV 2025) Table 3, CaptainCook4D error detection, segmental F1@0.5
# (normal / error / mean), for GTG2Vid and the EgoPED baseline they report.
PUBLISHED = {
    "microwaveeggsandwich": {"GTG2Vid": (16.7, 12.8, 14.8), "EgoPED": (16.3, 6.8, 11.5)},
    "breakfastburritos": {"GTG2Vid": (16.9, 19.7, 18.3), "EgoPED": (16.3, 8.2, 12.2)},
    "cucumberraita": {"GTG2Vid": (18.2, 9.9, 14.0), "EgoPED": (14.1, 9.5, 11.8)},
}
SHORT = {"microwaveeggsandwich": "Sandwich", "breakfastburritos": "Burritos",
         "cucumberraita": "Raita"}


def match_with_types(events: list[dict], intervals: list[tuple[float, float]], tol: float):
    """Greedy rule of `metrics.match_alerts`; returns, per interval, the type of the
    alert that hit it (None if missed)."""
    alerts = sorted(((e["t"], e["type"]) for e in events if e["type"] in ALERT_TYPES),
                    key=lambda a: a[0])
    hit: list[str | None] = [None] * len(intervals)
    for t, typ in alerts:
        for j, (a, b) in enumerate(intervals):
            if hit[j] is None and a <= t <= b + tol:
                hit[j] = typ
                break
    return hit


# alert kinds that the graph rules raise for each error kind
TYPED_ALERTS = {"Order Error": {EventType.OUT_OF_ORDER.value, EventType.SKIPPED.value},
                "Missing Step": {EventType.SKIPPED.value}}


def chance_recall(ds: CaptainCook4D, graph, per_video: list[dict], tol: float,
                  n: int = 200, seed: int = 0) -> dict:
    """Per category recall of a system that raises the same number of alerts in each
    video at uniformly random times (mean over `n` draws). In CaptainCook4D error
    videos most steps carry some error, so frequent alerts hit them by chance; this
    is the bar for the per category numbers."""
    rng = np.random.default_rng(seed)
    hit = {c: 0.0 for c in ERROR_CATEGORIES}
    tot = {c: 0 for c in ERROR_CATEGORIES}
    for v in per_video:
        ann = ds.annotations[v["video_id"]]
        ivs = tagged_intervals(ann, graph, ds.gt_omitted(v["video_id"]))
        k = sum(e["type"] in ALERT_TYPES for e in v["events"])
        dur = v["n_frames"]
        for _, _, tags in ivs:
            for c in tags & set(tot):
                tot[c] += 1
        for _ in range(n):
            ev = [{"t": float(t), "type": "repeated"} for t in rng.uniform(0, dur, k)]
            for (_, _, tags), h in zip(ivs, match_with_types(ev, [(a, b) for a, b, _ in ivs], tol)):
                if h:
                    for c in tags & set(hit):
                        hit[c] += 1.0 / n
    return {c: {"hit": hit[c], "total": tot[c], "rate": hit[c] / tot[c]} for c in tot if tot[c]}


def category_recall(ds: CaptainCook4D, graph, per_video: list[dict], tol: float) -> dict:
    """Alert recall per official error category, two ways:

    * intervals: over alert matching intervals carrying the category (one interval
      can carry several, e.g. Measurement + Order on the same step);
    * instances: over official (step, category) annotations. A Missing Step counts
      as hit when the interval where it becomes visible (first dependent step) was
      hit; omissions with no dependent step performed count as missed.
    Also: which alert type hit each category, and for Missing Step whether the
    tracker ended the video with the step never started (end of video omission).
    """
    cats = {c: {"hit": 0, "total": 0, "by_alert": {}} for c in ERROR_CATEGORIES}
    inst = {c: {"hit": 0, "total": 0} for c in ERROR_CATEGORIES}
    miss_end = {"never_started": 0, "total": 0, "no_reveal_interval": 0}
    for v in per_video:
        vid = v["video_id"]
        ann, om = ds.annotations[vid], ds.gt_omitted(vid)
        ivs = tagged_intervals(ann, graph, om)
        hit = match_with_types(v["events"], [(a, b) for a, b, _ in ivs], tol)
        by_iv = {(a, b): h for (a, b, _), h in zip(ivs, hit)}
        for (a, b, tags), h in zip(ivs, hit):
            for c in tags & set(cats):
                cats[c]["total"] += 1
                if h:
                    cats[c]["hit"] += 1
                    cats[c]["by_alert"][h] = cats[c]["by_alert"].get(h, 0) + 1
        for s in ann.segments:
            for c in set(getattr(s, "tags", ())) & set(inst):
                inst[c]["total"] += 1
                inst[c]["hit"] += int(by_iv.get((s.start, s.end)) is not None)
        for o in om:
            inst[MISSING]["total"] += 1
            later = graph.descendants(o)
            reveal = next((seg for seg in ann.segments if seg.action in later), None)
            if reveal is None:
                miss_end["no_reveal_interval"] += 1
            elif by_iv.get((reveal.start, reveal.end)) is not None:
                inst[MISSING]["hit"] += 1
            miss_end["total"] += 1
            miss_end["never_started"] += int(o not in v["pred_steps"])

    def rate(d):
        return {**d, "rate": d["hit"] / d["total"] if d["total"] else float("nan")}

    # Typed recall: the hit came from the alert meant for that error kind.
    typed = {}
    for c, kinds in TYPED_ALERTS.items():
        d = cats.get(c)
        if d and d["total"]:
            h = sum(n for k, n in d["by_alert"].items() if k in kinds)
            typed[c] = {"hit": h, "total": d["total"], "alerts": sorted(kinds),
                        "rate": h / d["total"]}

    return {"intervals": {c: rate(d) for c, d in cats.items() if d["total"]},
            "typed": typed,
            "chance": chance_recall(ds, graph, per_video, tol),
            "instances": {c: rate(d) for c, d in inst.items() if d["total"]},
            "missing_step_end_of_video": {
                **miss_end, "rate": (miss_end["never_started"] / miss_end["total"]
                                     if miss_end["total"] else float("nan"))}}


def reference_ed(per_video: list[dict]) -> dict:
    """ED F1@0.5 of the two constant predictors on the same labels, for scale."""
    out = {}
    for name, val in (("all_normal", False), ("all_error", True)):
        c = np.stack([M.ed_segment_counts(v["gt_errors"], np.full(len(v["gt_errors"]), val))
                      for v in per_video]).sum(0)
        out[name] = {k: float(x) for k, x in M.ed_f1_from_counts(c).items()}
    return out


def fit_classifier(ds: CaptainCook4D, graph, dirs, window: int, C: float) -> ClassifierScorer:
    labels = [0] + graph.ids
    embs, ys = [], []
    for vid in ds.split("training"):
        e = load_features(dirs, vid)
        ann = ds.annotations[vid]
        y = ann.frame_actions(1.0)
        err = ann.frame_errors(1.0)
        n = min(len(e), len(y))
        y = y[:n].copy()
        y[err[:n]] = -1  # training videos are normal, but leave error frames out if any
        embs.append(e[:n])
        ys.append(y)
    seen = set(np.concatenate(ys).tolist())
    unseen = [s for s in graph.ids if s not in seen]
    if unseen:
        print(f"  warning: steps never labelled in training: {unseen} "
              f"({[graph.step(s).name for s in unseen]}); the classifier can't predict them")
    return ClassifierScorer.fit(labels, embs, ys, window=window, C=C)


def run_task(args, task: str, feat: str) -> dict:
    ds = CaptainCook4D(args.root, task, args.official, labels=args.labels)
    graph = ds.task_graph()
    if feat == "oracle":
        # Upper bound for the graph rules: the "features" are the ground truth step
        # as a one hot vector, so recognition is perfect up to the classifier's
        # softmax. Steps never labelled in training still can't be predicted.
        labels = [0] + graph.ids
        eye = np.eye(len(labels), dtype=np.float32)

        def feats_of(vid):
            return eye[[labels.index(int(a)) for a in ds.annotations[vid].frame_actions(1.0)]]

        tr = ds.split("training")
        scorer = ClassifierScorer.fit(labels, [feats_of(v) for v in tr],
                                      [ds.annotations[v].frame_actions(1.0) for v in tr],
                                      window=1, C=args.C, with_anomaly=False)
    else:
        dirs = [Path(args.emb_root) / FEATURE_DIRS[f] / f"captaincook_{task}"
                for f in feat.split("+")]
        scorer = fit_classifier(ds, graph, dirs, args.window, args.C)

        def feats_of(vid):
            return load_features(dirs, vid)
    cfg = EvalConfig()
    per_video = []
    for vid in ds.split("test"):
        embs = feats_of(vid)
        n = ds.annotations[vid].n_frames(1.0)
        if abs(len(embs) - n) > 1:
            raise ValueError(f"{vid}: {len(embs)} feature rows, labels give {n} at 1 fps")
        per_video.append(run_video(graph, scorer, embs, ds.annotations[vid], cfg, None, None,
                                   ds.gt_omitted(vid)))
    res = summarize(per_video, ds, graph, cfg)
    res.update({
        "dataset": "CaptainCook4D", "features": feat, "labels": args.labels,
        "classifier": {"window": args.window, "C": args.C, "train_videos": ds.split("training")},
        "tracker_preset": "classifier",
        "per_category": category_recall(ds, graph, per_video, cfg.alert_tolerance_s),
        "reference_ED_F1@0.5": reference_ed(per_video),
        "official_tag_counts_test": _sum_tags(ds, ds.split("test")),
        "published_ED_F1@0.5": PUBLISHED.get(task),
    })
    return res


def _sum_tags(ds, vids) -> dict:
    out: dict[str, int] = {}
    for v in vids:
        for k, n in ds.error_tags(v).items():
            out[k] = out.get(k, 0) + n
    return out


def result_path(results: Path, task: str, feat: str, labels: str) -> Path:
    tag = feat.replace("+", "-") + ("" if labels == "gtg2vid" else "_official")
    return results / f"captaincook_{task}_{tag}.json"


# ------------------------------------------------------------------ table
def _f(x, d=1, scale=100.0):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * scale:.{d}f}"


def _name(feat: str) -> str:
    return "Oracle steps + tracker (upper bound)" if feat == "oracle" else f"SousVision ({feat})"


def make_table(results: Path, feats: list[str]) -> str:
    rows = []
    lines = [
        "# CaptainCook4D: SousVision vs published error detection",
        "",
        "Test split of GTG2Vid's release (Sandwich 9, Burritos 7, Raita 8 videos; training is "
        "5 / 5 / 10 normal videos). SousVision = step classifier (logistic regression, 3 s causal "
        "pooling, C 10) trained on the normal training videos + the online graph tracker "
        "(classifier preset) on the official CaptainCook4D task graphs. Frame metrics use "
        "GTG2Vid's frame labels sampled at 1 fps; published numbers are from GTG2Vid (ICCV 2025) "
        "Table 3 and are computed by their code at 10 fps, so the comparison is indicative.",
        "",
        "## Error detection, segmental F1@0.5 (normal / error / mean)",
        "",
        "| Task | Method | ED N | ED E | ED mean | Alert P | Alert R | Alert F1 | False alerts / 10 min "
        "| Delay (s) | Step acc | Bal. EDA | Micro AUC | Omission IoU | Omission acc |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task in ["microwaveeggsandwich", "breakfastburritos", "cucumberraita"]:
        for meth, (n, e, m) in PUBLISHED[task].items():
            lines.append(f"| {SHORT[task]} | {meth} (published) | {n} | {e} | {m} |"
                         + " |" * 10)
        for feat in feats:
            p = result_path(results, task, feat, "gtg2vid")
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            eg, lv = r["egoper"], r["live"]
            rows.append((task, feat, r))
            lines.append(
                f"| {SHORT[task]} | {_name(feat)} | {_f(eg['ED_F1@0.5_normal'])} | "
                f"{_f(eg['ED_F1@0.5_error'])} | {_f(eg['ED_F1@0.5'])} | "
                f"{_f(lv['alert_precision'], 2, 1)} | {_f(lv['alert_recall'], 2, 1)} | "
                f"{_f(lv['alert_f1'], 2, 1)} | {lv['false_alerts_per_10min']:.1f} | "
                f"{lv['detection_delay_s_median']:.0f} | {_f(lv['step_frame_acc'])} | "
                f"{_f(eg['EDA_balanced_sweep'])} | {_f(eg['micro_AUC'])} | "
                f"{_f(eg['omission_IoU'])} | {_f(eg['omission_acc'])} |")
        if rows and rows[-1][0] == task:
            ref = rows[-1][2]["reference_ED_F1@0.5"]
            for name, label in (("all_normal", "never flag"), ("all_error", "flag every frame")):
                d = ref[name]
                lines.append(f"| {SHORT[task]} | {label} (reference) | {_f(d['normal'])} | "
                             f"{_f(d['error'])} | {_f(d['mean'])} |" + " |" * 10)
    lines += ["", "Mean over the three tasks (ED mean): "]
    for feat in feats:
        vals = [r["egoper"]["ED_F1@0.5"] for t, f, r in rows if f == feat]
        if len(vals) == 3:
            lines[-1] += f"{_name(feat)} {np.mean(vals) * 100:.1f}; "
    lines[-1] += ("GTG2Vid {:.1f}; EgoPED {:.1f}.".format(
        np.mean([PUBLISHED[t]["GTG2Vid"][2] for t in PUBLISHED]),
        np.mean([PUBLISHED[t]["EgoPED"][2] for t in PUBLISHED])))

    lines += ["", "## Order and Missing Step errors (what the graph rules target)", "",
              "Recall over alert matching intervals: an alert hits when it fires between the "
              "step's start and 10 s after its end; a Missing Step's interval is the first "
              "performed step that depends on it. *Any* = any alert; *typed* = an out of order or "
              "skip alert for Order, a skip alert for Missing Step; *chance* = the same number of "
              "alerts per video at random times (mean of 200 draws). *End* = missing steps the "
              "tracker never saw start by the end of the video.", "",
              "| Task | System | Order any | Order typed | Order chance | Missing any | "
              "Missing typed | Missing chance | Missing end |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    pooled: dict[str, dict[str, list[float]]] = {}

    def cell(d):
        return f"{d['hit']:.0f}/{d['total']}" if d else ""

    for task, feat, r in rows:
        pc = r["per_category"]
        acc = pooled.setdefault(feat, {})
        out = []
        for c in ("Order Error", "Missing Step"):
            a, t, ch = pc["intervals"].get(c), pc["typed"].get(c), pc["chance"].get(c)
            out += [cell(a), cell(t), f"{ch['rate']:.0%}" if ch else ""]
            for key, d in (("any", a), ("typed", t), ("chance", ch)):
                if d:
                    v = acc.setdefault(f"{c}|{key}", [0.0, 0])
                    v[0] += d["hit"]
                    v[1] += d["total"]
        me = pc["missing_step_end_of_video"]
        lines.append(f"| {SHORT[task]} | {_name(feat)} | " + " | ".join(out)
                     + f" | {me['never_started']}/{me['total']} |")
    for feat, acc in pooled.items():
        def pr(k, acc=acc):
            h, t = acc.get(k, (0, 0))
            return f"{h:.0f}/{t} ({h / t:.0%})" if t else ""
        lines.append(f"| **All** | {_name(feat)} | " + " | ".join(
            pr(f"{c}|{k}") for c in ("Order Error", "Missing Step")
            for k in ("any", "typed", "chance")) + " | |")

    lines += ["", "## Alert recall for every category: hit / total (chance)", ""]
    cats = ERROR_CATEGORIES
    lines.append("| Task | System | " + " | ".join(cats) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in cats) + " |")
    for task, feat, r in rows:
        pc = r["per_category"]
        cells = []
        for c in cats:
            d, ch = pc["intervals"].get(c), pc["chance"].get(c)
            cells.append(f"{d['hit']}/{d['total']} ({ch['rate']:.0%})" if d else "")
        lines.append(f"| {SHORT[task]} | {_name(feat)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="CaptainCook4D folder of GTG2Vid's release")
    ap.add_argument("--official", default=str(REPO / "data/CaptainCook4D/official"))
    ap.add_argument("--tasks", nargs="+", default=CAPTAINCOOK_TASKS)
    ap.add_argument("--features", nargs="+", default=["videoclip", "siglip"],
                    help="videoclip, siglip, or a join like siglip+videoclip")
    ap.add_argument("--labels", default="gtg2vid", choices=["gtg2vid", "official"])
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--emb-root", default=str(REPO / "artifacts/embeddings"))
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--table", action="store_true", help="only write results/captaincook_table.md")
    args = ap.parse_args()
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)

    if not args.table:
        if not args.root:
            ap.error("--root is required unless --table")
        for task in args.tasks:
            for feat in args.features:
                print(f"== {task} / {feat} / labels={args.labels}")
                res = run_task(args, task, feat)
                out = result_path(results, task, feat, args.labels)
                out.write_text(json.dumps(res, indent=2, default=float))
                eg, lv = res["egoper"], res["live"]
                print(f"  ED F1@0.5 {eg['ED_F1@0.5'] * 100:.1f} (N {eg['ED_F1@0.5_normal'] * 100:.1f}"
                      f" / E {eg['ED_F1@0.5_error'] * 100:.1f}), alert P/R/F1 "
                      f"{lv['alert_precision']:.2f}/{lv['alert_recall']:.2f}/{lv['alert_f1']:.2f}, "
                      f"FA/10min {lv['false_alerts_per_10min']:.1f}, step acc "
                      f"{lv['step_frame_acc']:.3f}")
                print("  per category:", {c: f"{d['hit']}/{d['total']}" for c, d in
                                         res["per_category"]["intervals"].items()})
                print(f"  saved {out}")
    feats = list(dict.fromkeys(args.features))
    table = results / "captaincook_table.md"
    table.write_text(make_table(results, feats))
    print(f"table -> {table}")


if __name__ == "__main__":
    main()
