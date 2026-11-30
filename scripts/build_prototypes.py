"""Fit per step prototypes (k means on NORMAL training frames), EgoPED style.

    python scripts/build_prototypes.py --root data/EgoPER --task quesadilla \
        --emb-dir artifacts/embeddings/siglip-base/quesadilla
    -> artifacts/prototypes/quesadilla.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.scorer import PrototypeScorer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=2, help="prototypes per step (EgoPED uses 2)")
    ap.add_argument("--split", default="training")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    graph = ds.task_graph()
    xs, ys = [], []
    for vid in ds.split(args.split):
        f = Path(args.emb_dir) / f"{vid}.npy"
        if not f.exists():
            continue
        e = np.load(f).astype(np.float32)
        ann = ds.annotations[vid]
        lab, err = ann.frame_actions(args.fps), ann.frame_errors(args.fps)
        n = min(len(e), len(lab))
        keep = ~err[:n]  # normal frames only
        xs.append(e[:n][keep])
        ys.append(lab[:n][keep])
    x, y = np.concatenate(xs), np.concatenate(ys)
    scorer = PrototypeScorer.fit([0] + graph.ids, x, y, k=args.k)
    missing = [i for i in graph.ids if i not in scorer.protos]
    if missing:
        print(f"warning: no normal training frames for steps {missing}")
    out = Path(args.out or f"artifacts/prototypes/{args.task}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    scorer.save(out)
    print(f"saved {out} ({len(x)} frames, {len(scorer.protos)} labels)")


if __name__ == "__main__":
    main()
