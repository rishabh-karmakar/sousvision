"""Oracle upper bound: run the tracker on ground truth step sequences.

    python scripts/run_oracle_eval.py --root data/EgoPER --task tea --split test --noise 0.1

Each video becomes one hot rows at `--fps` from the annotation (action -1,
additions, maps to background 0), optionally corrupted, and goes through the
same `evaluate.run_video` and `evaluate.summarize` as the vision runs. With
`--noise 0` this measures what the graph rules can do with perfect recognition;
the noise sweep shows how fast that degrades.

Noise: every step segment (action > 0) is corrupted with probability p, by one
of, uniformly:
  delete   its frames become background
  replace  its frames become a random other step
  insert   a short burst (3 to 8 s) of a random other step inside it

Writes results/oracle_<task>_noise<p>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper.data import EgoPER, VideoAnnotation  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, run_video, summarize  # noqa: E402
from sousvision.graph import StepGraph  # noqa: E402
from sousvision.scorer import OracleScorer  # noqa: E402
from sousvision.tracker import TrackerConfig  # noqa: E402


def gt_label_sequence(ann: VideoAnnotation, fps: float) -> np.ndarray:
    lab = ann.frame_actions(fps).copy()
    lab[lab < 0] = 0
    return lab


def corrupt(labels: np.ndarray, ann: VideoAnnotation, fps: float, steps: list[int],
            p: float, rng: np.random.Generator) -> np.ndarray:
    out = labels.copy()
    if p <= 0:
        return out
    for s in ann.segments:
        if s.action <= 0:
            continue
        a, b = int(s.start * fps), min(int(s.end * fps), len(out))
        if b <= a or rng.random() >= p:
            continue
        others = [x for x in steps if x != s.action] or steps
        kind = rng.integers(3)
        if kind == 0:      # delete
            out[a:b] = 0
        elif kind == 1:    # replace
            out[a:b] = rng.choice(others)
        else:              # insert a short burst
            w = min(b - a, int(rng.integers(3, 9) * fps) or 1)
            c = a + int(rng.integers(0, b - a - w + 1))
            out[c:c + w] = rng.choice(others)
    return out


def one_hot(labels: np.ndarray, label_order: list[int]) -> np.ndarray:
    idx = {lab: i for i, lab in enumerate(label_order)}
    rows = np.zeros((len(labels), len(label_order)))
    rows[np.arange(len(labels)), [idx.get(int(x), 0) for x in labels]] = 1.0
    return rows


def run_oracle(ds: EgoPER, split: str, noise: float = 0.0, seed: int = 0,
               cfg: EvalConfig | None = None, tracker_cfg: TrackerConfig | None = None,
               graph: StepGraph | None = None) -> dict:
    cfg = cfg or EvalConfig()
    graph = graph or ds.task_graph()
    scorer = OracleScorer(graph)
    rng = np.random.default_rng(seed)
    per_video = []
    for vid in ds.split(split):
        ann = ds.annotations[vid]
        lab = corrupt(gt_label_sequence(ann, cfg.fps), ann, cfg.fps, graph.ids, noise, rng)
        per_video.append(run_video(graph, scorer, one_hot(lab, scorer.labels), ann, cfg,
                                   tracker_cfg, None, ds.gt_omitted(vid)))
    res = summarize(per_video, ds, graph, cfg)
    res["system"] = {"name": f"oracle (noise {noise:g})", "kind": "oracle",
                     "noise": noise, "seed": seed, "split": split}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="tea")
    ap.add_argument("--split", default="test")
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    for p in args.noise:
        res = run_oracle(ds, args.split, p, args.seed, EvalConfig(fps=args.fps))
        out = Path(args.out_dir) / f"oracle_{args.task}_noise{p:g}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, default=float))
        e, lv = res["egoper"], res["live"]
        print(f"noise {p:g}: EDA {e['EDA']:.3f} AUC {e['micro_AUC']:.3f} "
              f"alert F1 {lv['alert_f1']:.3f} step acc {lv['step_frame_acc']:.3f} -> {out}")


if __name__ == "__main__":
    main()
