"""One row per EgoPER task: our system next to the published EgoPED and GTG2Vid numbers.

Reads results/<task>_<system>.json (from run_classifier_eval.py / run_egoper_eval.py)
and writes results/summary_tasks.md.

    python scripts/make_task_summary.py --system classifier_videoclip
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["coffee", "oatmeal", "pinwheels", "quesadilla", "tea"]

spec = importlib.util.spec_from_file_location("mrt", ROOT / "scripts" / "make_results_table.py")
mrt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mrt)


def load(results: Path, name: str) -> dict | None:
    p = results / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(x, scale=100.0, fmt=".1f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x * scale, fmt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--system", default="classifier_videoclip")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = Path(args.results)

    head = ["Task", "Test videos", "Step acc", "AUC: ours / EgoPED", "Error F1@0.5 mean: ours / EgoPED / GTG2Vid",
            "Balanced EDA", "Alert P / R / F1", "False alerts /10 min", "Omission acc",
            "Oracle alert F1", "Never alert bal. EDA"]
    rows, sums = [], {}
    for task in TASKS:
        r = load(results, f"{task}_{args.system}")
        if r is None:
            rows.append([task] + ["not run"] + [""] * (len(head) - 2))
            continue
        e, lv = r["egoper"], r["live"]
        eda, auc, ed_egoped, ed_gtg = mrt._PUB[task]
        orc = load(results, f"oracle_{task}_noise0")
        never = load(results, f"baseline_{task}_never_alert")
        f1 = lv["alert_f1"] if lv["alert_f1"] == lv["alert_f1"] else 0.0
        vals = {"step": lv["step_frame_acc"], "auc": e["micro_AUC"], "ed": e["ED_F1@0.5"],
                "bal": e.get("EDA_balanced_sweep"), "p": lv["alert_precision"], "r": lv["alert_recall"],
                "f1": f1, "fa": lv["false_alerts_per_10min"], "om": e["omission_acc"],
                "pub_auc": auc / 100, "pub_ed_egoped": ed_egoped[2] / 100, "pub_ed_gtg": ed_gtg[2] / 100}
        for k, v in vals.items():
            if v is not None and v == v:
                sums.setdefault(k, []).append(v)
        rows.append([
            task, str(r["n_videos"]), f(vals["step"], 1, ".2f"),
            f"{f(vals['auc'])} / {auc:.1f}",
            f"{f(vals['ed'])} / {ed_egoped[2]:.1f} / {ed_gtg[2]:.1f}",
            f(vals["bal"]), f"{f(vals['p'], 1, '.2f')} / {f(vals['r'], 1, '.2f')} / {f(f1, 1, '.2f')}",
            f(vals["fa"], 1), f(vals["om"], 1, ".2f"),
            f(orc["live"]["alert_f1"], 1, ".2f") if orc else "n/a",
            f(never["egoper"].get("EDA_balanced_sweep")) if never else "n/a",
        ])
    if sums:
        m = {k: sum(v) / len(v) for k, v in sums.items()}
        n = len(sums.get("auc", []))
        rows.append([
            f"**mean of {n}**", "", f(m.get("step"), 1, ".2f"),
            f"{f(m.get('auc'))} / {f(m.get('pub_auc'))}",
            f"{f(m.get('ed'))} / {f(m.get('pub_ed_egoped'))} / {f(m.get('pub_ed_gtg'))}",
            f(m.get("bal")), f"{f(m.get('p'), 1, '.2f')} / {f(m.get('r'), 1, '.2f')} / {f(m.get('f1'), 1, '.2f')}",
            f(m.get("fa"), 1), f(m.get("om"), 1, ".2f"), "", ""])

    md = ["# SousVision on all EgoPER tasks", "",
          f"System: `{args.system}` (results/<task>_{args.system}.json). Published EgoPED and GTG2Vid numbers "
          "are copied from their papers (EgoPER CVPR 2024 Table 3; GTG2Vid ICCV 2025 Table 3); both are offline "
          "methods at 10 fps, ours runs online at 1 fps. Official test splits.", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    out = Path(args.out or results / "summary_tasks.md")
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
