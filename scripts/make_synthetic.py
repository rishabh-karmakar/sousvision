"""Create a small synthetic EgoPER style dataset to smoke test the scripts without
downloading anything.

    python scripts/make_synthetic.py --out data/synthetic
    python scripts/build_prototypes.py --root data/synthetic/data --task quesadilla \
        --emb-dir data/synthetic/emb
    python scripts/run_egoper_eval.py --root data/synthetic/data --task quesadilla \
        --emb-dir data/synthetic/emb --scorer proto --prototypes artifacts/prototypes/quesadilla.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper.synthetic import make_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--task", default="quesadilla")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    make_dataset(out / "data", out / "emb", task=args.task, seed=args.seed)
    print(f"wrote {out / 'data'} and {out / 'emb'}")


if __name__ == "__main__":
    main()
