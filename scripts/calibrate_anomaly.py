"""Calibrate the prototype anomaly score on held out normal frames (never test).

The anomaly score is a logistic of the per step z score (distance to the step's
nearest prototype, in std units of its training frames). Uncalibrated, it is 0.5
at z = 2 and the tracker alerts when its 3 s mean reaches 0.8; on EgoPER tea that
never happened. Training frames sit closer to their own prototypes than new
videos do, so in sample statistics are the wrong reference. This script:

1. runs grouped CV over the training videos: the recogniser and prototypes are
   refit on the other folds, then the held out normal frames are scored exactly
   as live (anomaly of the recogniser's own step guess, skipped on background);
2. sets z_cal per step = the `--quantile` of held out z for that step guess, so
   anomaly 0.5 means "as unusual as that share of normal frames";
3. picks the logistic slope: the steepest one whose simulated ANOMALY alerts
   (3 s window mean >= the tracker's anomaly_threshold, once per step segment) on
   the held out normal videos stay within `--fa-budget` per 10 min;
4. writes z_cal and slope into the saved model (a backup of the original is kept).

    python scripts/calibrate_anomaly.py --root data/EgoPER --task tea \
        --emb-dir artifacts/embeddings/siglip-base/tea --scorer classifier \
        --model artifacts/classifiers/tea.joblib
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.scorer import PrototypeScorer  # noqa: E402
from sousvision.tracker import TrackerConfig  # noqa: E402

SLOPES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
QUANTILES = [0.90, 0.95]  # at most 10% of normal frames flagged


def load(ds, emb_dir, vids):
    E, Y = [], []
    for v in vids:
        f = Path(emb_dir) / f"{v}.npy"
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


def fit(kind, labels, E, Y, window, C):
    if kind == "classifier":
        return ClassifierScorer.fit(labels, E, Y, window=window, C=C)
    x, y = np.concatenate(E), np.concatenate(Y)
    keep = y >= 0
    p = PrototypeScorer.fit(labels, x[keep], y[keep], k=2)
    p.temperature = 0.005
    return p


def guesses_and_z(kind, model, labels, e):
    """Per frame step guess and z score of that guess, as the live pipeline sees them."""
    proto = model.proto if kind == "classifier" else model
    probs = model.probs_batch(e) if kind == "classifier" else np.stack([model.probs(x) for x in e])
    guess = np.array(labels)[probs.argmax(1)]
    z = np.array([proto.z_score(x, g) if g != 0 else np.nan for x, g in zip(e, guess)], dtype=float)
    return guess, z


def simulate_alerts(guess, a, window, thr) -> int:
    """ANOMALY alerts: within each run of the same non background guess, alert once
    when the mean of the last `window` anomaly values reaches thr."""
    n, i = 0, 0
    while i < len(guess):
        j = i
        while j < len(guess) and guess[j] == guess[i]:
            j += 1
        if guess[i] != 0:
            seg = a[i:j]
            for t in range(window - 1, len(seg)):
                if np.nanmean(seg[t - window + 1: t + 1]) >= thr:
                    n += 1
                    break
        i = j
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--scorer", choices=["classifier", "proto"], required=True,
                    help="classifier: the app's recogniser; proto: also used by hybrid")
    ap.add_argument("--model", required=True, help="the saved model to calibrate in place")
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--fa-budget", type=float, default=2.0, help="anomaly alerts per 10 min")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--C", type=float, default=10.0)
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    labels = [0] + ds.task_graph().ids
    vids = ds.split("training") + ds.split("validation")  # all normal; never test
    E, Y = load(ds, args.emb_dir, vids)
    folds = np.arange(len(E)) % args.folds

    held_guess, held_z, held_len = [], [], 0
    for k in range(args.folds):
        tr = [i for i in range(len(E)) if folds[i] != k]
        model = fit(args.scorer, labels, [E[i] for i in tr], [Y[i] for i in tr], args.window, args.C)
        for i in (i for i in range(len(E)) if folds[i] == k):
            g, z = guesses_and_z(args.scorer, model, labels, E[i])
            held_guess.append(g)
            held_z.append(z)
            held_len += len(g)
        print(f"fold {k}: {sum(folds == k)} held out videos")

    allg, allz = np.concatenate(held_guess), np.concatenate(held_z)
    thr = TrackerConfig.for_scorer(args.scorer).anomaly_threshold
    minutes10 = held_len / 600.0

    def calibrate(q):
        pooled = float(np.nanquantile(allz, q))
        zc = {}
        for lab in labels[1:]:
            zz = allz[(allg == lab) & ~np.isnan(allz)]
            zc[lab] = float(np.quantile(zz, q)) if len(zz) >= 30 else pooled
        return zc, pooled

    # The anchor quantile q sets frame flags (anomaly >= 0.5 on a share 1 - q of
    # normal frames); the slope sets how far above it an alert needs (3 s mean >=
    # thr means z >= z_cal + ln(thr / (1 - thr)) / slope). Most sensitive pair
    # within the alert budget wins; ties go to the flatter slope, which keeps the
    # score graded for AUC.
    rows, best = [], None
    for q in sorted(set(QUANTILES + [args.quantile])):
        zc, pooled = calibrate(q)
        mean_zc = float(np.mean(list(zc.values())))
        for a in SLOPES:
            n = 0
            for g, z in zip(held_guess, held_z):
                c = np.array([zc.get(int(x), pooled) for x in g])
                n += simulate_alerts(g, 1.0 / (1.0 + np.exp(-a * (z - c))), 3, thr)
            rate = n / minutes10
            alert_z = mean_zc + np.log(thr / (1 - thr)) / a
            rows.append({"quantile": q, "slope": a, "alerts_per_10min": rate,
                         "alert_z": alert_z, "mean_z_cal": mean_zc})
            if rate <= args.fa_budget and (best is None or alert_z < best["alert_z"] - 1e-9):
                best = rows[-1]
            print(f"q {q:.2f} slope {a:5.2f}: {rate:5.2f} alerts per 10 min, alert at z ~ {alert_z:.2f}")
    if best is None:
        best = min(rows, key=lambda r: r["alerts_per_10min"])
        print("no setting meets the budget; using the quietest")
    z_cal, pooled = calibrate(best["quantile"])
    chosen = best["slope"]

    path = Path(args.model)
    backup = path.with_name(path.stem + ".uncalibrated" + path.suffix)
    if not backup.exists():
        shutil.copy2(path, backup)
    if args.scorer == "classifier":
        model = ClassifierScorer.load(path)
        stats = model.proto.stats
    else:
        model = PrototypeScorer.load(path)
        stats = model.stats
    for lab, st in stats.items():
        if lab in z_cal:
            st.z_cal, st.slope = z_cal[lab], chosen
    model.save(path)

    # named after the model file, so calibrating several models never overwrites a record
    out = Path(f"results/anomaly_calibration_{path.name.split('.')[0]}_{args.scorer}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "task": args.task, "scorer": args.scorer, "model": str(path), "quantile": best["quantile"],
        "fa_budget_per_10min": args.fa_budget, "alert_threshold": thr, "slope": chosen,
        "z_cal": {str(k): v for k, v in z_cal.items()}, "pooled_z_cal": pooled,
        "held_out_minutes": held_len / 60.0, "sweep": rows,
        "protocol": "grouped CV over training + validation videos (all normal), model refit "
                    "per fold, step guesses from the recogniser as live; test never used"}, indent=2))
    print(f"slope {chosen}, z_cal per step {json.dumps({k: round(v, 2) for k, v in z_cal.items()})}")
    print(f"saved {path} (backup {backup.name}), {out}")


if __name__ == "__main__":
    main()
