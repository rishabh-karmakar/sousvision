"""Collect results/*.json into one markdown table.

    python scripts/make_results_table.py --results results --task tea

One row per system: EDA with 95% bootstrap CI, micro AUC, omission IoU/acc,
alert P/R/F1, median detection delay, false alerts per 10 min, step frame
accuracy, decide latency p50/p95. The published EgoPED row is copied from the
paper (not recomputed). Writes <results>/table.md.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# Copied from the EgoPER paper (CVPR 2024), EgoPED on tea. Not recomputed.
PUBLISHED = {
    "tea": {"name": "EgoPED (published)", "EDA": 56.0, "AUC": 66.0},
}

VISION_NAMES = {
    "text": "SousVision text (zero shot)",
    "proto": "SousVision proto (few shot)",
    "hybrid": "SousVision hybrid",
    "hybrid_nograph": "hybrid, no graph (anomaly only)",
    "hybrid_noanomaly": "hybrid, no anomaly (graph only)",
}

# group order in the table
GROUPS = ["published", "baseline", "vision", "ablation", "oracle"]

COLUMNS = ["System", "EDA % [95% CI]", "micro AUC %", "Omission IoU / acc", "Alert P / R / F1",
           "Median delay s", "False alerts /10 min", "Step frame acc", "Decide p50 / p95 ms"]


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def _f(x, fmt: str, scale: float = 1.0) -> str:
    return format(x * scale, fmt) if _ok(x) else "n/a"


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
    lo, hi = e.get("EDA_ci95", (float("nan"), float("nan")))
    eda = f"{_f(e['EDA'], '.1f', 100)} [{_f(lo, '.1f', 100)}, {_f(hi, '.1f', 100)}]"
    p, r, f1 = lv["alert_precision"], lv["alert_recall"], lv["alert_f1"]
    if not _ok(f1) and _ok(r):  # no alerts at all: F1 is 0 by convention
        f1 = 0.0
    return [
        name,
        eda,
        _f(e["micro_AUC"], ".1f", 100),
        f"{_f(e['omission_IoU'], '.2f')} / {_f(e['omission_acc'], '.2f')}",
        f"{_f(p, '.2f')} / {_f(r, '.2f')} / {_f(f1, '.2f')}",
        _f(lv["detection_delay_s_median"], ".1f"),
        _f(lv["false_alerts_per_10min"], ".1f"),
        _f(lv["step_frame_acc"], ".2f"),
        ("n/a" if (res.get("system") or {}).get("kind") == "baseline"
         else f"{_f(lv['decide_ms_p50'], '.2f')} / {_f(lv['decide_ms_p95'], '.2f')}"),
    ]


def published_row(task: str) -> list[str] | None:
    p = PUBLISHED.get(task)
    if not p:
        return None
    return [p["name"], f"{p['EDA']:.1f}", f"{p['AUC']:.1f}"] + ["n/a"] * (len(COLUMNS) - 3)


def build_table(results_dir: Path, task: str) -> tuple[str, dict[str, dict]]:
    entries = []
    loaded = {}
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
        entries.append((GROUPS.index(group), key, name, res))
        loaded[path.stem] = res
    entries.sort(key=lambda x: (x[0], x[1], x[2]))

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    pub = published_row(task)
    if pub:
        lines.append("| " + " | ".join(pub) + " |")
    for _, _, name, res in entries:
        lines.append("| " + " | ".join(row(name, res)) + " |")
    return "\n".join(lines), loaded


def notes(task: str, loaded: dict[str, dict]) -> list[str]:
    out = []
    any_res = next(iter(loaded.values()), None)
    if any_res:
        n = any_res["n_videos"]
        out.append(f"* {task} test split, {n} videos, 1 fps. EDA CI is a 95% bootstrap over videos.")
    out.append("* EgoPED row copied from the EgoPER paper (CVPR 2024), not recomputed; its other "
               "columns were not reported.")
    na = loaded.get(f"baseline_{task}_never_alert")
    if na:
        out.append(f"* EDA is pooled over ground truth segments, and most segments are normal, so "
                   f"\"never alert\" already reaches {na['egoper']['EDA'] * 100:.1f}. Read EDA "
                   f"together with AUC and alert F1; EDA alone rewards staying silent. It also "
                   f"means our EDA is not on the same scale as the published EgoPED 56.0 (a "
                   f"silent system would beat it), so check our EDA against the official "
                   f"definition before comparing the two.")
    fl = loaded.get(f"baseline_{task}_fixed_time_loo")
    if fl:
        s = fl["system"]
        out.append(f"* Fixed time: one alert per video at t s. Training and validation have only "
                   f"normal videos, so t cannot be tuned there. \"LOO\" picks t by alert F1 on the "
                   f"other test videos (t = {s['t_s_min']:g} to {s['t_s_max']:g} s, median "
                   f"{s['t_s_median']:g}); \"test best\" uses all test videos and is an optimistic "
                   f"ceiling for this baseline.")
    if any(k.startswith(f"oracle_{task}") for k in loaded):
        out.append("* Oracle: ground truth step labels as one hot scores through the same tracker "
                   "(no anomaly score). Noise p corrupts each step segment with probability p "
                   "(delete, replace or insert a random step; seed 0). It bounds what the graph "
                   "rules can catch with perfect recognition: slips, corrections and "
                   "modifications are invisible to it. Alert F1 and AUC rise with a little noise "
                   "because random alerts often land inside one of the many error intervals "
                   "(10 s tolerance), so alert F1 is a lenient measure.")
    hy, hn = loaded.get(f"{task}_hybrid"), loaded.get(f"{task}_hybrid_noanomaly")
    if hy and hn and hy["live"]["alert_f1"] == hn["live"]["alert_f1"]:
        out.append("* The anomaly score never raises an alert at the current threshold (hybrid and "
                   "its no anomaly ablation have the same alerts, and no graph raises none); it "
                   "only changes the frame score used by EDA and AUC.")
    out.append("* Alert F1 is 0 when a system raises no alerts (precision undefined). Decide "
               "latency excludes SigLIP encoding.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--task", default="tea")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results_dir = Path(args.results)
    table, loaded = build_table(results_dir, args.task)
    md = "\n".join([f"# SousVision results: EgoPER {args.task}", "", table, "", *notes(args.task, loaded), ""])
    out = Path(args.out) if args.out else results_dir / "table.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
