"""Collect results/*.json into markdown tables.

    python scripts/make_results_table.py --results results --task tea

Three tables, all from the JSON files the eval scripts write:

1. Main: EDA (official style threshold sweep, with 95% CI), EDA at 0.5,
   balanced EDA (sweep, with CI), micro AUC (with CI), omission IoU/acc, alert
   P/R/F1 (F1 CI), median delay, false alerts per 10 min, step frame accuracy,
   decide latency p50/p95. The published EgoPED row is copied from the paper.
2. Per error type: share of error segments flagged at the 0.5 threshold, and
   alert recall per type (omissions included).
3. Paired bootstrap over the same test videos: each system minus the
   reference (hybrid by default) on balanced EDA (sweep) and alert F1.

CIs resample whole videos. Writes <results>/table.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper import metrics as M  # noqa: E402

# Copied from the EgoPER paper (CVPR 2024), EgoPED on tea. Not recomputed.
# The official code reports EDA as the mean over a threshold sweep.
# EgoPED: EDA and AUC from the EgoPER paper (CVPR 2024, Table 3); its error detection F1
# (normal / error / mean) as reported in GTG2Vid (ICCV 2025, Table 3). GTG2Vid reports
# no EDA or AUC. Copied, not recomputed.
_PUB = {  # task: (EgoPED EDA, EgoPED AUC, EgoPED ED F1, GTG2Vid ED F1)
    "quesadilla": (62.7, 65.6, (30.1, 25.2, 27.7), (40.4, 22.6, 31.5)),
    "oatmeal": (51.4, 65.1, (29.3, 12.9, 21.1), (58.5, 36.4, 47.4)),
    "pinwheels": (59.6, 55.0, (14.6, 24.5, 19.6), (30.6, 16.0, 23.3)),
    "coffee": (55.3, 58.3, (9.5, 8.9, 9.2), (33.1, 4.0, 18.6)),
    "tea": (56.0, 66.0, (36.3, 34.0, 35.1), (51.5, 37.0, 44.2)),
}
PUBLISHED = {
    task: [{"name": "EgoPED (published)", "EDA": eda, "AUC": auc, "ED": ed_egoped},
           {"name": "GTG2Vid (published)", "EDA": None, "AUC": None, "ED": ed_gtg}]
    for task, (eda, auc, ed_egoped, ed_gtg) in _PUB.items()
}

VISION_NAMES = {
    "text": "SousVision text (zero shot)",
    "proto": "SousVision proto (few shot)",
    "hybrid": "SousVision hybrid",
    "classifier": "SousVision classifier",
    "classifier_text0.3": "classifier + text (w 0.3)",
    "classifier_videoclip": "classifier, VideoCLIP features (offline)",
    "classifier_videoclip_uncal": "classifier, VideoCLIP, uncalibrated anomaly",
    "hybrid_nograph": "hybrid, no graph (anomaly only)",
    "hybrid_noanomaly": "hybrid, no anomaly (graph only)",
}

GROUPS = ["published", "baseline", "vision", "ablation", "oracle"]

COLUMNS = ["System", "EDA sweep % [95% CI]", "EDA@0.5 %", "Balanced EDA % [95% CI]",
           "micro AUC % [95% CI]", "Error F1@0.5 N / E / mean % [CI]", "Omission IoU / acc", "Alert P / R / F1 [F1 CI]",
           "Median delay s", "False alerts /10 min", "Step frame acc", "Decide p50 / p95 ms"]

ERROR_TYPES = ["Modification", "Slip", "Correction", "Addition"]


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _f(x, fmt: str, scale: float = 1.0) -> str:
    return format(x * scale, fmt) if _ok(x) else "n/a"


def _ci(ci, fmt: str, scale: float = 1.0) -> str:
    if not ci:
        return ""
    return f" [{_f(ci[0], fmt, scale)}, {_f(ci[1], fmt, scale)}]"


def classify(path: Path, res: dict, task: str) -> tuple[str, str, float] | None:
    """(group, display name, sort key) or None if the file is not for this task."""
    if res.get("task") not in (None, task):
        return None
    sysinfo = res.get("system") or {}
    stem = path.stem
    if sysinfo.get("kind") == "oracle":
        return "oracle", f"oracle steps, noise {sysinfo['noise']:g}", float(sysinfo["noise"])
    if sysinfo.get("kind") == "baseline":
        order = ["never alert", "fixed time (LOO", "fixed time (test", "flag every"]
        k = next((i for i, o in enumerate(order) if sysinfo["name"].startswith(o)), 9)
        return "baseline", sysinfo["name"], k
    prefix = f"{task}_"
    if stem.startswith(prefix):
        tag = stem[len(prefix):]
        keys = list(VISION_NAMES)
        group = "ablation" if ("nograph" in tag or "noanomaly" in tag) else "vision"
        return group, VISION_NAMES.get(tag, tag), keys.index(tag) if tag in keys else 99
    return None


def row(name: str, res: dict) -> list[str]:
    e, lv = res["egoper"], res["live"]
    eda = (f"{_f(e['EDA_sweep'], '.1f', 100)}{_ci(e.get('EDA_sweep_ci95'), '.1f', 100)}"
           if "EDA_sweep" in e else
           f"n/a (old file; EDA@0.5 {_f(e['EDA'], '.1f', 100)})")
    bal = (f"{_f(e['EDA_balanced_sweep'], '.1f', 100)}"
           f"{_ci(e.get('EDA_balanced_sweep_ci95'), '.1f', 100)}" if "EDA_balanced_sweep" in e
           else "n/a")
    p, r, f1 = lv["alert_precision"], lv["alert_recall"], lv["alert_f1"]
    if not _ok(f1) and _ok(r):  # no true positives: F1 is 0 by convention
        f1 = 0.0
    baseline = (res.get("system") or {}).get("kind") == "baseline"
    return [
        name,
        eda,
        _f(e.get("EDA_thr", e["EDA"]), ".1f", 100),
        bal,
        f"{_f(e['micro_AUC'], '.1f', 100)}{_ci(e.get('micro_AUC_ci95'), '.1f', 100)}",
        (f"{_f(e['ED_F1@0.5_normal'], '.1f', 100)} / {_f(e['ED_F1@0.5_error'], '.1f', 100)} / "
         f"{_f(e['ED_F1@0.5'], '.1f', 100)}{_ci(e.get('ED_F1@0.5_ci95'), '.1f', 100)}"
         if "ED_F1@0.5" in e else "n/a"),
        f"{_f(e['omission_IoU'], '.2f')} / {_f(e['omission_acc'], '.2f')}",
        f"{_f(p, '.2f')} / {_f(r, '.2f')} / {_f(f1, '.2f')}{_ci(lv.get('alert_f1_ci95'), '.2f')}",
        _f(lv["detection_delay_s_median"], ".1f"),
        _f(lv["false_alerts_per_10min"], ".1f"),
        _f(lv["step_frame_acc"], ".2f"),
        ("n/a" if baseline
         else f"{_f(lv['decide_ms_p50'], '.2f')} / {_f(lv['decide_ms_p95'], '.2f')}"),
    ]


def published_rows(task: str) -> list[list[str]]:
    rows = []
    for p in PUBLISHED.get(task, []):
        n, err, mean = p["ED"]
        cells = [p["name"], _f(p["EDA"], ".1f"), "n/a", "n/a", _f(p["AUC"], ".1f"),
                 f"{n:.1f} / {err:.1f} / {mean:.1f}"]
        rows.append(cells + ["n/a"] * (len(COLUMNS) - len(cells)))
    return rows


def _md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def load_entries(results_dir: Path, task: str) -> list[tuple[str, str, dict]]:
    """[(stem, display name, result)] sorted by table group."""
    entries = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            res = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(res, dict) or "egoper" not in res or "live" not in res:
            continue
        c = classify(path, res, task)
        if c is None:
            continue
        group, name, key = c
        entries.append((GROUPS.index(group), key, name, path.stem, res))
    entries.sort(key=lambda x: (x[0], x[1], x[2]))
    return [(stem, name, res) for _, _, name, stem, res in entries]


def build_table(results_dir: Path, task: str) -> tuple[str, dict[str, dict]]:
    entries = load_entries(results_dir, task)
    rows = []
    rows += published_rows(task)
    rows += [row(name, res) for _, name, res in entries]
    return _md(COLUMNS, rows), {stem: res for stem, _, res in entries}


def per_type_table(entries: list[tuple[str, str, dict]]) -> str | None:
    have = [(n, r) for _, n, r in entries if "per_type" in r]
    if not have:
        return None
    types = list(ERROR_TYPES)
    for _, r in have:
        for k in r["per_type"]["segment_detection"]:
            if k not in types:
                types.append(k)
    totals = have[0][1]["per_type"]
    header = (["System"] + [f"{t} seg (n={totals['segment_detection'].get(t, {}).get('total', 0)})"
                            for t in types]
              + [f"{t} alert (n={totals['alert_recall'].get(t, {}).get('total', 0)})"
                 for t in types + ["Omission"]])
    rows = []
    for name, r in have:
        sd, ar = r["per_type"]["segment_detection"], r["per_type"]["alert_recall"]
        rows.append([name] + [_f(sd.get(t, {}).get("rate"), ".2f") for t in types]
                    + [_f(ar.get(t, {}).get("rate"), ".2f") for t in types + ["Omission"]])
    return _md(header, rows)


def _stats_for(res: dict):
    """Per video arrays aligned by video id, or None for files without them."""
    pv = res.get("per_video") or []
    if not pv or "eda_counts_sweep" not in pv[0]:
        return None
    return {v["video_id"]: (np.array(v["eda_counts_sweep"]), np.array(v["alert_counts"])) for v in pv}


def paired_table(entries: list[tuple[str, str, dict]], ref_stem: str, n_boot: int = 2000) -> str | None:
    by_stem = {s: (n, r) for s, n, r in entries}
    if ref_stem not in by_stem:
        return None
    ref = _stats_for(by_stem[ref_stem][1])
    if ref is None:
        return None
    rows = []
    for stem, name, res in entries:
        if stem == ref_stem:
            continue
        st = _stats_for(res)
        if st is None:
            continue
        vids = sorted(set(st) & set(ref))
        if not vids:
            continue
        A = (np.stack([st[v][0] for v in vids]), np.stack([st[v][1] for v in vids]))
        B = (np.stack([ref[v][0] for v in vids]), np.stack([ref[v][1] for v in vids]))

        def bal(x):
            return lambda idx: float(np.nanmean(M.balanced_eda_from_counts(x[0][idx].sum(0))))

        def f1(x):
            return lambda idx: float(M.alert_f1_from_counts(x[1][idx].sum(0)))

        db = M.paired_bootstrap(bal(A), bal(B), len(vids), n_boot)
        df = M.paired_bootstrap(f1(A), f1(B), len(vids), n_boot)
        rows.append([name, str(len(vids)),
                     f"{db['diff'] * 100:+.1f}{_ci(db['ci95'], '+.1f', 100)}", _f(db["p"], ".3f"),
                     f"{df['diff']:+.2f}{_ci(df['ci95'], '+.2f')}", _f(df["p"], ".3f")])
    if not rows:
        return None
    ref_name = by_stem[ref_stem][0]
    header = ["System", "videos", f"Diff balanced EDA pts vs {ref_name} [95% CI]", "p",
              f"Diff alert F1 vs {ref_name} [95% CI]", "p"]
    return _md(header, rows)


def notes(task: str, loaded: dict[str, dict]) -> list[str]:
    out = []
    any_res = next(iter(loaded.values()), None)
    if any_res:
        n = any_res["n_videos"]
        out.append(f"* {task} test split, {n} videos, 1 fps. All CIs are 95% bootstraps that "
                   f"resample whole videos.")
    out.append("* EDA follows the official EgoPER code: ground truth segments (runs of the same "
               "step and error state, background included), an error segment is right if any "
               "frame is flagged, a normal one if none is, pooled over videos. \"EDA sweep\" is "
               "the mean over 41 thresholds, as the official code reports it (we sweep [0, 1] "
               "on our frame score); \"EDA@0.5\" is one operating point. The EgoPED row is copied "
               "from the paper (CVPR 2024), not recomputed.")
    out.append("* Error F1@0.5 is GTG2Vid's error detection score (ICCV 2025, Table 3): segmental "
               "F1 at IoU 0.5 over runs of normal and of error frames, normal (N), error (E) and "
               "their mean, pooled over videos; ours flags frames at score >= 0.5. The EgoPED and "
               "GTG2Vid rows are copied from GTG2Vid's table. They are offline, at 10 fps, and "
               "GTG2Vid's test split holds 35 tea videos like ours; ours is online at 1 fps, so "
               "segment boundaries are coarser. Reimplemented from the paper's description, not "
               "their code.")
    if any("videoclip" in k for k in loaded):
        out.append("* VideoCLIP rows use the Ego4D pretrained VideoCLIP features shipped with "
                   "EgoPER (subsampled to 1 fps) instead of SigLIP images. They were extracted "
                   "offline with a clip window we do not know, which may reach slightly past time "
                   "t, so they are an upper bound for a live system; the app runs SigLIP. The "
                   "classifier trains on the 26 training videos that have these features (SigLIP: "
                   "42); the test set is the same 35 videos.")
    na = loaded.get(f"baseline_{task}_never_alert")
    if na:
        e = na["egoper"]
        sweep = e.get("EDA_sweep", e["EDA"])
        out.append(f"* Most segments are normal, so \"never alert\" already reaches EDA "
                   f"{sweep * 100:.1f}, above the published EgoPED number. Pooled EDA rewards "
                   f"silence. Balanced EDA (mean of error segment recall and normal segment "
                   f"accuracy, swept the same way) puts any constant predictor at 50 and is the "
                   f"fairer comparison; the paired tests use it.")
    fl = loaded.get(f"baseline_{task}_fixed_time_loo")
    if fl:
        s = fl["system"]
        out.append(f"* Fixed time: one alert per video at t s. Training and validation have only "
                   f"normal videos, so t cannot be tuned there. \"LOO\" picks t by alert F1 on the "
                   f"other test videos (t = {s['t_s_min']:g} to {s['t_s_max']:g} s, median "
                   f"{s['t_s_median']:g}); \"test best\" uses all test videos and is an optimistic "
                   f"ceiling for this baseline.")
    oracles = [r for k, r in loaded.items() if k.startswith(f"oracle_{task}")]
    if oracles:
        n_seeds = max(len((r.get("system") or {}).get("seeds") or [0]) for r in oracles)
        sds = [r["seed_sd"]["egoper.EDA_balanced_sweep"] for r in oracles if "seed_sd" in r]
        seed_txt = (f"; noise rows pool {n_seeds} seeds, whose balanced EDA varies by "
                    f"{min(sds) * 100:.1f} to {max(sds) * 100:.1f} pts (sd across seeds)"
                    if sds else "; one seed")
        out.append("* Oracle: ground truth step labels as one hot scores through the same tracker "
                   "(no anomaly score). Noise p corrupts each step segment with probability p "
                   f"(delete, replace or insert a random step{seed_txt}). It bounds what the graph "
                   "rules can catch with perfect recognition: slips, corrections and "
                   "modifications are invisible to it. Alert F1 rises with a little noise "
                   "because random alerts often land inside one of the many error intervals "
                   "(10 s tolerance), so alert F1 is a lenient measure.")
    hy, hn = loaded.get(f"{task}_hybrid"), loaded.get(f"{task}_hybrid_noanomaly")
    if hy and hn and hy["live"]["alert_f1"] == hn["live"]["alert_f1"]:
        out.append("* The anomaly score never raises an alert at the current threshold (hybrid and "
                   "its no anomaly ablation have the same alerts, and no graph raises none); it "
                   "only changes the frame score used by EDA and AUC.")
    out.append("* Alert F1 is 0 when a system has no true positive alerts. Decide latency "
               "excludes SigLIP encoding. Paired p values are two sided bootstrap p values, "
               "not corrected for multiple comparisons.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--task", default="tea")
    ap.add_argument("--reference", default=None, help="result stem for paired tests "
                    "(default <task>_hybrid)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results_dir = Path(args.results)
    table, loaded = build_table(results_dir, args.task)
    entries = load_entries(results_dir, args.task)
    parts = [f"# SousVision results: EgoPER {args.task}", "", table, ""]
    pt = per_type_table(entries)
    if pt:
        parts += ["## Per error type", "",
                  "Segment columns: share of error segments with a flagged frame at the 0.5 "
                  "threshold. Alert columns: share of error intervals hit by an alert.", "",
                  pt, ""]
    pd = paired_table(entries, args.reference or f"{args.task}_hybrid")
    if pd:
        parts += ["## Paired comparisons", "", pd, ""]
    parts += ["## Notes", "", *notes(args.task, loaded), ""]
    md = "\n".join(parts)
    out = Path(args.out) if args.out else results_dir / "table.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
