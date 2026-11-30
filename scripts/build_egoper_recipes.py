"""Write EgoPER task graphs (with real step names) as recipe JSON for the live app.

    python scripts/build_egoper_recipes.py --root data/EgoPER
    -> recipes/egoper/<task>.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.task_graphs import EGOPER_TASKS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="recipes/egoper")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for task in EGOPER_TASKS:
        ds = EgoPER(args.root, task)
        g = ds.task_graph()
        n_actions = len([k for k, v in ds.action2idx.items() if v > 0])
        if n_actions != len(g.ids):
            print(f"warning: {task}: annotation has {n_actions} step names, graph has "
                  f"{len(g.ids)} steps. Check task_graph.txt from the download.")
        g.save(out / f"{task}.json")
        print(f"{task}: {len(g.ids)} steps -> {out / (task + '.json')}")


if __name__ == "__main__":
    main()
