"""Evaluate SousVision on an EgoPER task from cached embeddings.

    python scripts/run_egoper_eval.py --root data/EgoPER --task quesadilla \
        --emb-dir artifacts/embeddings/siglip-base/quesadilla --scorer hybrid \
        --prototypes artifacts/prototypes/quesadilla.npz

Ablations: --no-graph, --no-anomaly, --scorer text|proto|hybrid, --fps (must match
the embeddings), and every TrackerConfig field as a flag (--enter-threshold,
--min-consecutive, --soft-done-prob, ...) or --tracker-config results/tuned_tea.json.
Unset flags fall back to SOUSVISION_* env vars, then to the built in defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, evaluate  # noqa: E402
from sousvision.factory import build_encoder, build_scorer  # noqa: E402
from sousvision.tracker import TrackerConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scorer", default="hybrid", choices=["text", "proto", "hybrid"])
    ap.add_argument("--prototypes", default=None)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-anomaly", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--text-temperature", type=float, default=None)
    ap.add_argument("--proto-temperature", type=float, default=None)
    TrackerConfig.add_cli_args(ap)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    graph = ds.task_graph()
    encoder = build_encoder("siglip") if args.scorer in ("text", "hybrid") else None
    if args.tracker_config:  # also carries the tuned temperatures
        os.environ["SOUSVISION_TRACKER_CONFIG"] = args.tracker_config
    scorer = build_scorer(args.scorer, graph, encoder, args.prototypes,
                          args.text_temperature, args.proto_temperature)
    cfg = EvalConfig(fps=args.fps, use_graph=not args.no_graph, use_anomaly=not args.no_anomaly,
                     error_threshold=args.threshold)
    tcfg = TrackerConfig.from_args(args, scorer=args.scorer)
    print(f"tracker: {tcfg.to_dict()}")
    res = evaluate(ds, scorer, args.emb_dir, args.split, cfg, tcfg, graph=graph)
    res["tracker"] = tcfg.to_dict()

    tag = f"{args.task}_{args.scorer}" + ("_nograph" if args.no_graph else "") + \
          ("_noanomaly" if args.no_anomaly else "")
    out = Path(args.out or f"results/{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({"egoper": res["egoper"], "live": res["live"]}, indent=2, default=float))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
