"""Train the step classifier (classifier.py) on a task's training videos.

    python scripts/train_classifier.py --root data/EgoPER --task coffee \
        --emb-dir artifacts/embeddings/videoclip/coffee \
        --out artifacts/classifiers/coffee_videoclip.uncalibrated.joblib

Defaults (3 s causal pooling, C = 10) are what grouped CV picked on tea for both
SigLIP and VideoCLIP (scripts/recognition_study.py). Training videos without
embeddings are skipped and counted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="training")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--C", type=float, default=10.0)
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    labels = [0] + ds.task_graph().ids
    E, Y, missing = [], [], []
    for v in ds.split(args.split):
        f = Path(args.emb_dir) / f"{v}.npy"
        if not f.exists():
            missing.append(v)
            continue
        e = np.load(f).astype(np.float32)
        ann = ds.annotations[v]
        y = ann.frame_actions(1.0)
        y[ann.frame_errors(1.0)] = -1  # error frames and unknown actions are left out
        n = min(len(e), len(y))
        E.append(e[:n])
        Y.append(y[:n])
    if not E:
        raise SystemExit(f"no {args.split} embeddings in {args.emb_dir}")
    model = ClassifierScorer.fit(labels, E, Y, window=args.window, C=args.C)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"{args.task}: trained on {len(E)} videos ({len(missing)} without embeddings), "
          f"{sum(len(y) for y in Y)} frames -> {args.out}")


if __name__ == "__main__":
    main()
