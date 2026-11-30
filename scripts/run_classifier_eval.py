"""Evaluate SousVision with the step classifier (scripts/recognition_study.py) on EgoPER.

Same pipeline, tracker and metrics as run_egoper_eval.py; writes the same JSON format.

    python scripts/run_classifier_eval.py --root data/EgoPER --task tea \
        --emb-dir artifacts/embeddings/siglip-base/tea --classifier artifacts/classifiers/tea.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, evaluate  # noqa: E402
from sousvision.scorer import HybridScorer, TextScorer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--w-text", type=float, default=0.0, help="mix in the zero shot text scorer")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-anomaly", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    graph = ds.task_graph()
    scorer = ClassifierScorer.load(args.classifier)
    if args.w_text > 0:
        from sousvision.factory import build_encoder
        scorer = HybridScorer(TextScorer.from_graph(graph, build_encoder("siglip"), 0.01), scorer,
                              args.w_text)
    cfg = EvalConfig(use_graph=not args.no_graph, use_anomaly=not args.no_anomaly)
    res = evaluate(ds, scorer, args.emb_dir, args.split, cfg, graph=graph)
    tag = f"{args.task}_classifier" + (f"_text{args.w_text:g}" if args.w_text else "") + \
          ("_nograph" if args.no_graph else "") + ("_noanomaly" if args.no_anomaly else "")
    out = Path(args.out or f"results/{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({"egoper": res["egoper"], "live": res["live"]}, indent=2, default=float))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
