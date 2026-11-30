"""Which step recogniser should SousVision use? Grouped cross-validation on the
training videos picks the variant; validation and test are only reported.

Variants: k-means prototypes (current) and logistic regression, each with causal
temporal pooling over the last w seconds of 1 fps embeddings.

    python scripts/recognition_study.py --root data/EgoPER --task tea \
        --emb-dir artifacts/embeddings/siglip-base/tea
    -> results/recognition_<task>.json, artifacts/classifiers/<task>.joblib (best variant)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.classifier import ClassifierScorer, causal_pool  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.scorer import PrototypeScorer  # noqa: E402


def load(ds: EgoPER, emb_dir: Path, vids: list[str]):
    """Embeddings and frame labels; error frames and unknown actions become -1."""
    E, Y = [], []
    for v in vids:
        f = emb_dir / f"{v}.npy"
        if not f.exists():
            continue
        e = np.load(f).astype(np.float32)
        ann = ds.annotations[v]
        y = ann.frame_actions(1.0)
        y[ann.frame_errors(1.0)] = -1
        n = min(len(e), len(y))
        E.append(e[:n])
        Y.append(y[:n])
    return E, Y


def accuracy(scorer_probs, labels, E, Y) -> dict:
    lab = np.array(labels)
    hit_fg = n_fg = hit_all = n_all = 0
    for e, y in zip(E, Y):
        pred = lab[scorer_probs(e).argmax(1)]
        ok = y >= 0
        fg = y > 0
        hit_all += (pred[ok] == y[ok]).sum()
        n_all += ok.sum()
        hit_fg += (pred[fg] == y[fg]).sum()
        n_fg += fg.sum()
    return {"step_acc": float(hit_fg / max(n_fg, 1)), "frame_acc": float(hit_all / max(n_all, 1))}


def proto_probs(proto: PrototypeScorer, window: int):
    return lambda e: np.stack([proto.probs(x) for x in causal_pool(e, window)])


def fit_variant(kind, labels, E, Y, window, C):
    if kind == "proto":
        x = np.concatenate([causal_pool(e, window) for e in E])
        y = np.concatenate(Y)
        keep = y >= 0
        p = PrototypeScorer.fit(labels, x[keep], y[keep], k=2)
        p.temperature = 0.005
        return proto_probs(p, window), p
    s = ClassifierScorer.fit(labels, E, Y, window=window, C=C, with_anomaly=False)
    return s.probs_batch, s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--windows", default="1,3,5,8,12")
    ap.add_argument("--Cs", default="0.1,1,10")
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    labels = [0] + ds.task_graph().ids
    emb_dir = Path(args.emb_dir)
    train = ds.split("training")
    E, Y = load(ds, emb_dir, train)
    windows = [int(w) for w in args.windows.split(",")]
    Cs = [float(c) for c in args.Cs.split(",")]
    variants = [("proto", w, None) for w in windows] + \
               [("logreg", w, c) for w, c in itertools.product(windows, Cs)]

    folds = np.arange(len(E)) % args.folds  # videos are listed by subject, so this mixes them
    rows = []
    for kind, w, c in variants:
        t0 = time.time()
        accs = []
        for k in range(args.folds):
            tr = [i for i in range(len(E)) if folds[i] != k]
            te = [i for i in range(len(E)) if folds[i] == k]
            probs, _ = fit_variant(kind, labels, [E[i] for i in tr], [Y[i] for i in tr], w, c)
            accs.append(accuracy(probs, labels, [E[i] for i in te], [Y[i] for i in te]))
        row = {"kind": kind, "window": w, "C": c,
               "cv_step_acc": float(np.mean([a["step_acc"] for a in accs])),
               "cv_frame_acc": float(np.mean([a["frame_acc"] for a in accs]))}
        rows.append(row)
        print(f"{kind:6s} w={w:2d} C={c!s:5s}  cv step acc {row['cv_step_acc']:.3f}  "
              f"frame acc {row['cv_frame_acc']:.3f}  ({time.time() - t0:.0f}s)")

    best = max(rows, key=lambda r: r["cv_step_acc"])
    best_proto = max((r for r in rows if r["kind"] == "proto"), key=lambda r: r["cv_step_acc"])
    report = {"task": args.task, "cv": rows, "best": best}
    for name, r in (("best", best), ("best_proto", best_proto),
                    ("baseline_proto_w1", next(r for r in rows if r["kind"] == "proto" and r["window"] == 1))):
        probs, model = fit_variant(r["kind"], labels, E, Y, r["window"], r["C"])
        report[name] = {**r}
        for split in ("validation", "test"):
            Es, Ys = load(ds, emb_dir, ds.split(split))
            report[name][split] = accuracy(probs, labels, Es, Ys)
        print(f"{name}: {r['kind']} w={r['window']} C={r['C']}  "
              f"val {report[name]['validation']['step_acc']:.3f}  test {report[name]['test']['step_acc']:.3f}")

    if best["kind"] == "logreg":
        s = ClassifierScorer.fit(labels, E, Y, window=best["window"], C=best["C"])
        out = Path(f"artifacts/classifiers/{args.task}.joblib")
        s.save(out)
        print(f"saved {out}")
    out = Path(f"results/recognition_{args.task}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
