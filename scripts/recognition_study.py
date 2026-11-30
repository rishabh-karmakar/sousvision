"""Which step recogniser should SousVision use? Grouped cross-validation on the
training videos picks the variant; validation and test are only reported.

Variants: k-means prototypes (current) and logistic regression, each with causal
temporal pooling over the last w seconds of 1 fps embeddings. Folds hold out
whole videos.

One feature set (the original study; saves the best classifier for the app):

    python scripts/recognition_study.py --root data/EgoPER --task tea \
        --emb-dir artifacts/embeddings/siglip-base/tea
    -> results/recognition_<task>.json, artifacts/classifiers/<task>.joblib (best variant)

Compare feature sets on the videos that have every one of them ("+" joins
folders; each part is L2-normalised before concatenation). Nothing is saved to
artifacts/classifiers unless --save-classifier is given:

    python scripts/recognition_study.py --root data/EgoPER --task tea \
        --features siglip=artifacts/embeddings/siglip-base/tea \
                   videoclip=artifacts/embeddings/videoclip/tea \
                   siglip+videoclip=artifacts/embeddings/siglip-base/tea+artifacts/embeddings/videoclip/tea \
        --group all --out results/recognition_features_tea.json
    -> results/recognition_features_tea.json["groups"]["all"] (other groups kept)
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
from sousvision.features import available, load_features, parse_feature_set  # noqa: E402
from sousvision.scorer import PrototypeScorer  # noqa: E402

SPLITS = ("training", "validation", "test")


def load(ds, dirs: list[Path], vids: list[str]):
    """Features and frame labels; error frames and unknown actions become -1.
    Videos missing from any folder are skipped."""
    E, Y = [], []
    for v in available(dirs, vids):
        e = load_features(dirs, v)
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


def _fold_acc(kind, labels, E, Y, folds, k, w, c):
    tr = [i for i in range(len(E)) if folds[i] != k]
    te = [i for i in range(len(E)) if folds[i] == k]
    probs, _ = fit_variant(kind, labels, [E[i] for i in tr], [Y[i] for i in tr], w, c)
    return accuracy(probs, labels, [E[i] for i in te], [Y[i] for i in te])


def study(labels, data: dict, windows, Cs, n_folds=5, jobs=1, log=print) -> dict:
    """data[split] = (E, Y) for split in training/validation/test. CV on training
    chooses the variant; the chosen ones are refit on all training videos and
    scored once on validation and test."""
    from joblib import Parallel, delayed

    E, Y = data["training"]
    variants = [("proto", w, None) for w in windows] + \
               [("logreg", w, c) for w, c in itertools.product(windows, Cs)]
    folds = np.arange(len(E)) % n_folds  # videos are listed by subject, so this mixes them
    t0 = time.time()
    accs = Parallel(n_jobs=jobs)(
        delayed(_fold_acc)(kind, labels, E, Y, folds, k, w, c)
        for kind, w, c in variants for k in range(n_folds))
    rows = []
    for i, (kind, w, c) in enumerate(variants):
        a = accs[i * n_folds:(i + 1) * n_folds]
        row = {"kind": kind, "window": w, "C": c,
               "cv_step_acc": float(np.mean([x["step_acc"] for x in a])),
               "cv_step_acc_sd": float(np.std([x["step_acc"] for x in a])),
               "cv_frame_acc": float(np.mean([x["frame_acc"] for x in a]))}
        rows.append(row)
        log(f"  {kind:6s} w={w:2d} C={c!s:5s}  cv step acc {row['cv_step_acc']:.3f}"
            f" +- {row['cv_step_acc_sd']:.3f}  frame acc {row['cv_frame_acc']:.3f}")
    log(f"  cv done in {time.time() - t0:.0f}s")

    best = max(rows, key=lambda r: r["cv_step_acc"])
    best_proto = max((r for r in rows if r["kind"] == "proto"), key=lambda r: r["cv_step_acc"])
    report = {"cv": rows}
    chosen = [("best", best), ("best_proto", best_proto)]
    w1 = [r for r in rows if r["kind"] == "proto" and r["window"] == 1]
    if w1:
        chosen.append(("baseline_proto_w1", w1[0]))
    for name, r in chosen:
        probs, _ = fit_variant(r["kind"], labels, E, Y, r["window"], r["C"])
        report[name] = {**r}
        for split in ("validation", "test"):
            if split in data and data[split][0]:
                report[name][split] = accuracy(probs, labels, *data[split])
        log(f"  {name}: {r['kind']} w={r['window']} C={r['C']}  " + "  ".join(
            f"{s[:4]} {report[name][s]['step_acc']:.3f}" for s in ("validation", "test") if s in report[name]))
    return report


# How each feature would be computed in the live app, keyed by folder-set name part.
LIVE = {
    "siglip": "per frame: SigLIP base image encoder on the current camera frame (what the app runs now)",
    "videoclip": "needs a clip encoder: VideoCLIP TimeSformer over a short frame window, pretrained on Ego4D; "
                 "the shipped 10 fps features may use frames after t",
    "i3d": "needs a clip encoder: I3D (RGB, Kinetics) over a short frame window; "
           "the shipped 10 fps features may use frames after t",
}


def live_note(name: str) -> str:
    notes = [LIVE.get(p.split("-")[0], "unknown") for p in name.split("+")]
    return " AND ".join(notes)


def common_videos(ds, feature_dirs: dict, splits=SPLITS) -> tuple[dict, list[str]]:
    """Per split, the videos that have every feature set; plus the excluded ones."""
    keep, dropped = {}, []
    all_dirs = [d for dirs in feature_dirs.values() for d in dirs]
    for s in splits:
        vids = ds.split(s)
        keep[s] = available(all_dirs, vids)
        dropped += [v for v in vids if v not in keep[s]]
    return keep, dropped


def compare(ds, labels, feature_dirs: dict, windows, Cs, n_folds, jobs, log=print) -> dict:
    vids, dropped = common_videos(ds, feature_dirs)
    log(f"videos with all of {list(feature_dirs)}: "
        + ", ".join(f"{s} {len(v)}" for s, v in vids.items()) + f"; excluded {len(dropped)}")
    out = {"features": list(feature_dirs), "videos": {s: len(v) for s, v in vids.items()},
           "excluded": dropped, "results": {}}
    for name, dirs in feature_dirs.items():
        data = {s: load(ds, dirs, vids[s]) for s in vids}
        dim = int(data["training"][0][0].shape[1])
        log(f"{name} ({dim}-d)")
        rep = study(labels, data, windows, Cs, n_folds, jobs, log)
        out["results"][name] = {"dim": dim, "live": live_note(name),
                                "dirs": [str(d) for d in dirs], **rep}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--emb-dir", help="one feature set (folders joined with +)")
    ap.add_argument("--features", nargs="+", metavar="NAME=DIR[+DIR]",
                    help="compare several feature sets on the videos they all have")
    ap.add_argument("--group", default="default", help="key under 'groups' in --out (compare mode)")
    ap.add_argument("--out", help="output JSON (default results/recognition_<task>.json)")
    ap.add_argument("--save-classifier", action="store_true",
                    help="compare mode: also save each set's best logreg to artifacts/classifiers/<task>_<name>.joblib")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--windows", default="1,3,5,8,12")
    ap.add_argument("--Cs", default="0.1,1,10")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if bool(args.emb_dir) == bool(args.features):
        ap.error("give exactly one of --emb-dir or --features")

    from sousvision.egoper.data import EgoPER

    ds = EgoPER(args.root, args.task)
    labels = [0] + ds.task_graph().ids
    windows = [int(w) for w in args.windows.split(",")]
    Cs = [float(c) for c in args.Cs.split(",")]

    if args.emb_dir:
        dirs = parse_feature_set(args.emb_dir)
        data = {s: load(ds, dirs, ds.split(s)) for s in SPLITS}
        report = {"task": args.task, **study(labels, data, windows, Cs, args.folds, args.jobs)}
        best = report["best"]
        if best["kind"] == "logreg":
            s = ClassifierScorer.fit(labels, *data["training"], window=best["window"], C=best["C"])
            out = Path(f"artifacts/classifiers/{args.task}.joblib")
            s.save(out)
            print(f"saved {out}")
        out = Path(args.out or f"results/recognition_{args.task}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"saved {out}")
        return

    feature_dirs = {}
    for spec in args.features:
        name, _, path = spec.partition("=")
        feature_dirs[name] = parse_feature_set(path)
    res = compare(ds, labels, feature_dirs, windows, Cs, args.folds, args.jobs)
    res["settings"] = {"folds": args.folds, "windows": windows, "Cs": Cs}
    out = Path(args.out or f"results/recognition_features_{args.task}.json")
    doc = json.loads(out.read_text()) if out.exists() else {"task": args.task, "groups": {}}
    doc["groups"][args.group] = res
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    print(f"saved {out} [groups][{args.group}]")
    if args.save_classifier:
        vids, _ = common_videos(ds, feature_dirs, ("training",))
        for name, dirs in feature_dirs.items():
            b = res["results"][name]["best"]
            if b["kind"] != "logreg":
                continue
            s = ClassifierScorer.fit(labels, *load(ds, dirs, vids["training"]), window=b["window"], C=b["C"])
            p = Path(f"artifacts/classifiers/{args.task}_{name.replace('+', '_')}.joblib")
            s.save(p)
            print(f"saved {p}")


if __name__ == "__main__":
    main()
