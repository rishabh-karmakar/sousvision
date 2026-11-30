"""Frame level ROC curves from results/*.json as a standalone SVG (no plotting dependency).

    python scripts/plot_roc.py --results results --task tea

Draws the vision systems and the clean oracle, plus the chance diagonal, from
the `roc` field that evaluate.summarize stores. Writes <results>/roc_<task>.svg.
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

# Categorical slots 1 to 5 of the reference chart palette, fixed order.
SERIES = [
    ("{task}_hybrid", "SousVision hybrid", "#2a78d6"),
    ("{task}_proto", "proto (few shot)", "#eb6834"),
    ("{task}_text", "text (zero shot)", "#1baf7a"),
    ("oracle_{task}_noise0", "oracle steps (no noise)", "#eda100"),
    ("{task}_classifier", "step classifier", "#e87ba4"),
]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def _downsample(fpr: list[float], tpr: list[float], max_points: int = 400) -> list[tuple[float, float]]:
    pts = list(zip(fpr, tpr))
    if len(pts) <= max_points:
        return pts
    step = len(pts) / max_points
    keep = [pts[int(i * step)] for i in range(max_points)] + [pts[-1]]
    return keep


def render_svg(curves: list[tuple[str, str, float, list[tuple[float, float]]]], title: str,
               size: int = 360) -> str:
    left, top, right, bottom = 56, 44, 210, 48
    w, h = left + size + right, top + size + bottom

    def X(x):
        return left + x * size

    def Y(y):
        return top + (1 - y) * size

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
           f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" '
           f'aria-label="{escape(title)}">',
           f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>',
           f'<text x="{left}" y="24" font-size="14" font-weight="600" fill="{INK}">{escape(title)}</text>']
    for i in range(1, 5):  # recessive grid at 0.25 steps
        v = i / 4
        out.append(f'<line x1="{X(v):.1f}" y1="{Y(0):.1f}" x2="{X(v):.1f}" y2="{Y(1):.1f}" '
                   f'stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<line x1="{X(0):.1f}" y1="{Y(v):.1f}" x2="{X(1):.1f}" y2="{Y(v):.1f}" '
                   f'stroke="{GRID}" stroke-width="1"/>')
    out.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(0)}" stroke="{AXIS}" stroke-width="1"/>')
    out.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(0)}" y2="{Y(1)}" stroke="{AXIS}" stroke-width="1"/>')
    for i in range(5):
        v = i / 4
        out.append(f'<text x="{X(v):.1f}" y="{Y(0) + 16:.1f}" font-size="11" fill="{MUTED}" '
                   f'text-anchor="middle">{v:g}</text>')
        out.append(f'<text x="{X(0) - 8:.1f}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" '
                   f'text-anchor="end">{v:g}</text>')
    out.append(f'<text x="{X(0.5):.1f}" y="{h - 10}" font-size="12" fill="{INK2}" '
               f'text-anchor="middle">False positive rate (normal frames flagged)</text>')
    out.append(f'<text transform="translate(16 {Y(0.5):.1f}) rotate(-90)" font-size="12" fill="{INK2}" '
               f'text-anchor="middle">True positive rate (error frames flagged)</text>')
    out.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}" stroke="{MUTED}" '
               f'stroke-width="1.5" stroke-dasharray="4 4"/>')
    for name, color, auc, pts in curves:
        d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2" '
                   f'stroke-linejoin="round"><title>{escape(name)}: AUC {auc * 100:.1f}</title></polyline>')
    lx, ly = left + size + 20, top + 8
    for i, (name, color, auc, _) in enumerate(curves + [("chance", MUTED, 0.5, [])]):
        y = ly + i * 22
        dash = ' stroke-dasharray="4 4"' if name == "chance" else ""
        out.append(f'<line x1="{lx}" y1="{y}" x2="{lx + 18}" y2="{y}" stroke="{color}" '
                   f'stroke-width="2"{dash}/>')
        out.append(f'<text x="{lx + 26}" y="{y + 4}" font-size="12" fill="{INK}">{escape(name)}'
                   f'<tspan fill="{INK2}"> {auc * 100:.1f}</tspan></text>')
    out.append(f'<text x="{lx}" y="{ly + len(curves) * 22 + 30}" font-size="11" fill="{MUTED}">'
               f'micro AUC %, in legend</text>')
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--task", default="tea")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rd = Path(args.results)
    curves = []
    for stem, name, color in SERIES:
        f = rd / f"{stem.format(task=args.task)}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        roc = res.get("roc") or {}
        if not roc.get("fpr"):
            continue
        curves.append((name, color, res["egoper"]["micro_AUC"], _downsample(roc["fpr"], roc["tpr"])))
    if not curves:
        raise SystemExit(f"no ROC data in {rd}")
    svg = render_svg(curves, f"Frame level ROC, EgoPER {args.task} test")
    out = Path(args.out) if args.out else rd / f"roc_{args.task}.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"saved {out} ({len(curves)} curves)")


if __name__ == "__main__":
    main()
