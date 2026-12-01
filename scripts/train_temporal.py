"""Train the causal temporal step recogniser (src/sousvision/temporal.py) on one
EgoPER task and compare it with the logistic regression step classifier.

1. Grouped 5-fold CV on the training videos (folds hold out whole videos, same
   fold rule as recognition_study.py) over a small grid: depth (receptive field),
   width, causal local attention window, number of stages.
2. Retrain the CV best on all training videos; report validation and test step
   accuracy (share of step frames, not background or error, whose top-1 is right).
3. Run the trained scorer end to end through egoper.evaluate.evaluate on test,
   with the default tracker preset for its kind ("other" -> untuned), and the same
   for the baseline ClassifierScorer.fit(window=3, C=10) on the same features
   and videos (its kind -> the tuned "classifier" preset). Two extra rows swap
   presets so the recogniser and tracker effects can be told apart.

    python scripts/train_temporal.py --task tea --features videoclip
    python scripts/train_temporal.py --task tea --features siglip \
        --emb-dir ../sousvision/artifacts/embeddings/siglip-base/tea

Writes results/temporal_<task>_<features>.json and the model to
artifacts/temporal/<task>_<features>.pt. `--summary` rebuilds
results/temporal_summary.md from every results/temporal_*_*.json.

Splits are the official training/validation/test.txt shipped with GTG2Vid's
processed EgoPER (`--split-root`); annotations come from `--root`.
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

from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, evaluate  # noqa: E402
from sousvision.features import subsample  # noqa: E402
from sousvision.temporal import TemporalConfig, TemporalScorer, predict, train_model  # noqa: E402
from sousvision.tracker import TrackerConfig  # noqa: E402

PROJECT = Path("D:/!Columbia/COMS6998_LBGA/Project/SousVision")
MAIN = PROJECT / "sousvision"
SPLITS = ("training", "validation", "test")


class SplitEgoPER(EgoPER):
    """EgoPER with split files from another folder (<split_root>/<task>/<split>.txt)."""

    def __init__(self, root, task, split_root):
        super().__init__(root, task)
        self.split_root = Path(split_root)

    def split(self, name: str) -> list[str]:
        path = self.split_root / self.task / f"{name}.txt"
        ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        return [i for i in ids if i in self.annotations]


def videoclip_dir(task: str, split_root: Path, ds: EgoPER) -> Path:
    """1 fps VideoCLIP folder: the shared export if it exists, else our own cache
    (row round(t * 10) of the 10 fps features)."""
    shared = MAIN / "artifacts/embeddings/videoclip" / task
    src = split_root / task / f"{task}_videoclip_timesformer_256" / "vc_v_features_10fps"
    n_src = len(list(src.glob("*.npy")))
    if shared.is_dir() and len(list(shared.glob("*.npy"))) >= n_src:
        return shared
    out = MAIN / "artifacts/temporal/emb/videoclip" / task
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.npy")):
        dst = out / f.name
        if dst.exists():
            continue
        x = np.load(f, mmap_mode="r")
        ann = ds.annotations.get(f.stem)
        if ann is not None and len(x) != ann.n_frames(10):
            print(f"[warn] {f.stem}: {len(x)} rows at 10 fps, annotation expects {ann.n_frames(10)}")
        np.save(dst, np.ascontiguousarray(subsample(x, 1.0, 10.0)).astype(np.float32))
    return out


def load_split(ds: EgoPER, emb_dir: Path, vids: list[str]):
    """Features, labels (-1 = error frame or unknown action) and the ids kept."""
    E, Y, kept, missing = [], [], [], []
    for v in vids:
        f = emb_dir / f"{v}.npy"
        if not f.exists():
            missing.append(v)
            continue
        e = np.load(f).astype(np.float32)
        ann = ds.annotations[v]
        y = ann.frame_actions(1.0)
        y[ann.frame_errors(1.0)] = -1
        n = min(len(e), len(y))
        E.append(e[:n])
        Y.append(y[:n])
        kept.append(v)
    return E, Y, kept, missing


def step_acc(labels, P: list[np.ndarray], Y: list[np.ndarray]) -> float:
    lab = np.array(labels)
    hit = tot = 0
    for p, y in zip(P, Y):
        m = y > 0
        hit += int((lab[p.argmax(1)][m] == y[m]).sum())
        tot += int(m.sum())
    return hit / max(tot, 1)


def frame_acc(labels, P, Y) -> float:
    """All labelled frames, background included."""
    lab = np.array(labels)
    hit = tot = 0
    for p, y in zip(P, Y):
        m = y >= 0
        hit += int((lab[p.argmax(1)][m] == y[m]).sum())
        tot += int(m.sum())
    return hit / max(tot, 1)


def grid(args) -> list[TemporalConfig]:
    out = []
    for layers, width, attn, stages in itertools.product(args.layers, args.widths, args.attn,
                                                        args.stages):
        out.append(TemporalConfig(layers=layers, width=width, attn_window=attn, stages=stages,
                                  refine_layers=args.refine_layers, heads=4 if width >= 32 else 2))
    return out


def train_kw(args) -> dict:
    return dict(epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                smooth_weight=args.smooth, crop=args.crop)


def cross_validate(args, labels, E, Y, log=print) -> list[dict]:
    folds = np.arange(len(E)) % args.folds  # videos are listed by subject, so this mixes them
    rows = []
    for cfg in grid(args):
        t0 = time.time()
        accs = []
        for k in range(args.folds):
            tr = [i for i in range(len(E)) if folds[i] != k]
            te = [i for i in range(len(E)) if folds[i] == k]
            model = train_model(cfg, labels, [E[i] for i in tr], [Y[i] for i in tr],
                                seed=args.seed, **train_kw(args))
            accs.append(step_acc(labels, [predict(model, E[i], args.device) for i in te],
                                 [Y[i] for i in te]))
        row = {"cfg": vars(cfg) | {}, "rf": cfg.receptive_field(), "cv_step_acc": float(np.mean(accs)),
               "cv_sd": float(np.std(accs)), "folds": accs}
        rows.append(row)
        log(f"  L{cfg.layers} w{cfg.width} attn{cfg.attn_window} s{cfg.stages} rf {row['rf']}: "
            f"CV {100 * row['cv_step_acc']:.1f} +- {100 * row['cv_sd']:.1f}  ({time.time() - t0:.0f}s)")
    return rows


def lr_cv(labels, E, Y, n_folds, window=3, C=10.0) -> float:
    folds = np.arange(len(E)) % n_folds
    accs = []
    for k in range(n_folds):
        tr = [i for i in range(len(E)) if folds[i] != k]
        te = [i for i in range(len(E)) if folds[i] == k]
        s = ClassifierScorer.fit(labels, [E[i] for i in tr], [Y[i] for i in tr], window=window, C=C,
                                 with_anomaly=False)
        accs.append(step_acc(labels, [s.probs_batch(E[i]) for i in te], [Y[i] for i in te]))
    return float(np.mean(accs))


class TemporalReplay:
    """Plays back precomputed offline probabilities of a TemporalScorer, one video per
    reset() in split order. Offline equals live for this model (tests/test_temporal.py,
    and check_live() below), and replay avoids a network pass per tick, which is
    slow with long buffers on a busy CPU. Each tick checks the embedding matches."""

    def __init__(self, scorer: TemporalScorer, videos: list[np.ndarray]):
        self.labels = scorer.labels
        self._videos = videos
        self._probs = [scorer.probs_batch(e) for e in videos]
        self._v, self._i = -1, 0

    def reset(self) -> None:
        self._v, self._i = self._v + 1, 0

    def probs(self, emb):
        e = self._videos[self._v][self._i]
        assert np.array_equal(np.asarray(emb, np.float32), np.asarray(e, np.float32)), "replay out of sync"
        p = self._probs[self._v][self._i]
        self._i += 1
        return p

    def anomaly(self, emb, label):
        return None


def check_live(scorer: TemporalScorer, e: np.ndarray, n: int = 300) -> float:
    """Max |live - offline| over the first n frames of one video."""
    scorer.reset()
    live = np.stack([scorer.probs(x) for x in e[:n]])
    scorer.reset()
    return float(np.abs(live - scorer.probs_batch(e[:n])).max())


def e2e(ds, scorer, emb_dir, preset: str | None, graph) -> dict:
    """evaluate() on test. preset None = the default for the scorer's kind."""
    if isinstance(scorer, TemporalScorer):  # same kind ("other"), so the same default preset
        vids = [v for v in ds.split("test") if (Path(emb_dir) / f"{v}.npy").exists()]
        scorer = TemporalReplay(scorer, [np.load(Path(emb_dir) / f"{v}.npy") for v in vids])
    tcfg = None if preset is None else TrackerConfig.for_scorer(preset)
    t0 = time.time()
    res = evaluate(ds, scorer, emb_dir, "test", EvalConfig(), tracker_cfg=tcfg, graph=graph)
    eg, lv = res["egoper"], res["live"]
    return {
        "preset": preset or "default",
        "n_videos": res["n_videos"],
        "alert_precision": lv["alert_precision"], "alert_recall": lv["alert_recall"],
        "alert_f1": lv["alert_f1"], "alert_f1_ci95": lv.get("alert_f1_ci95"),
        "false_alerts_per_10min": lv["false_alerts_per_10min"],
        "detection_delay_s_median": lv["detection_delay_s_median"],
        "ED_F1@0.5": eg["ED_F1@0.5"], "ED_F1@0.5_ci95": eg["ED_F1@0.5_ci95"],
        "micro_AUC": eg["micro_AUC"], "EDA_balanced_sweep": eg["EDA_balanced_sweep"],
        "omission_IoU": eg["omission_IoU"],
        "step_frame_acc": lv["step_frame_acc"],
        "decide_ms_p50": lv["decide_ms_p50"], "decide_ms_p95": lv["decide_ms_p95"],
        "per_type_alert_recall": res["per_type"]["alert_recall"],
        "seconds": time.time() - t0,
    }


def run(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    ds = SplitEgoPER(args.root, args.task, args.split_root)
    graph = ds.task_graph()
    labels = [0, *graph.ids]
    if args.emb_dir:
        emb_dir = Path(args.emb_dir)
    elif args.features == "videoclip":
        emb_dir = videoclip_dir(args.task, Path(args.split_root), ds)
    else:
        emb_dir = MAIN / "artifacts/embeddings" / args.features / args.task
    print(f"[{args.task} {args.features}] features from {emb_dir}")

    data, missing = {}, {}
    for s in SPLITS:
        E, Y, kept, miss = load_split(ds, emb_dir, ds.split(s))
        data[s] = (E, Y, kept)
        missing[s] = miss
        print(f"  {s}: {len(kept)} videos, {sum(len(y) for y in Y)} frames, missing {len(miss)}"
              + (f" ({', '.join(miss[:4])}{'...' if len(miss) > 4 else ''})" if miss else ""))
    Etr, Ytr, _ = data["training"]

    # 1. CV over the grid
    t0 = time.time()
    rows = cross_validate(args, labels, Etr, Ytr)
    best = max(rows, key=lambda r: r["cv_step_acc"])
    cfg = TemporalConfig(**best["cfg"])
    print(f"  CV best: {best['cfg']} CV {100 * best['cv_step_acc']:.1f} ({time.time() - t0:.0f}s)")
    lr_cv_acc = lr_cv(labels, Etr, Ytr, args.folds)
    print(f"  logreg w3 C10 CV {100 * lr_cv_acc:.1f}")

    # 2. final models on all training videos
    scorer = TemporalScorer.fit(labels, Etr, Ytr, cfg, seed=args.seed, device=args.device,
                                **train_kw(args))
    scorer.meta.update({"task": args.task, "features": args.features, "emb_dir": str(emb_dir),
                        "cv_step_acc": best["cv_step_acc"]})
    model_path = Path(args.model_dir) / f"{args.task}_{args.features}.pt"
    scorer.save(model_path)
    Ete = data["test"][0]
    live_diff = check_live(scorer, max(Ete, key=len)) if Ete else float("nan")
    print(f"  live vs offline max |diff| on the longest test video: {live_diff:.2e}")
    base = ClassifierScorer.fit(labels, Etr, Ytr, window=3, C=10)
    base_noanom = ClassifierScorer(base.labels, base.clf, base.window, None)

    rec = {}
    for s in ("validation", "test"):
        E, Y, _ = data[s]
        if not E:
            continue
        Pt = [scorer.probs_batch(e) for e in E]
        Pb = [base.probs_batch(e) for e in E]
        rec[s] = {"temporal_step_acc": step_acc(labels, Pt, Y), "logreg_step_acc": step_acc(labels, Pb, Y),
                  "temporal_frame_acc": frame_acc(labels, Pt, Y), "logreg_frame_acc": frame_acc(labels, Pb, Y)}
        print(f"  {s}: step acc temporal {100 * rec[s]['temporal_step_acc']:.1f} "
              f"vs logreg {100 * rec[s]['logreg_step_acc']:.1f}")

    # 3. end to end on test through the same pipeline the app uses
    e2e_rows = {}
    if not args.no_e2e:
        for name, sc, preset in [("temporal", scorer, None), ("logreg", base, None),
                                 ("temporal_classifier_preset", scorer, "classifier"),
                                 ("logreg_noanomaly_untuned", base_noanom, "untuned")]:
            e2e_rows[name] = e2e(ds, sc, emb_dir, preset, graph)
            r = e2e_rows[name]
            print(f"  e2e {name:28s} P/R/F1 {r['alert_precision']:.2f}/{r['alert_recall']:.2f}/"
                  f"{r['alert_f1']:.2f}  FA/10min {r['false_alerts_per_10min']:.1f}  "
                  f"ED F1@.5 {r['ED_F1@0.5']:.1f}  AUC {r['micro_AUC']:.3f}  "
                  f"step acc {r['step_frame_acc']:.3f}  ({r['seconds']:.0f}s)")

    out = {
        "task": args.task, "features": args.features, "emb_dir": str(emb_dir),
        "videos": {s: len(data[s][2]) for s in SPLITS},
        "missing_features": {s: missing[s] for s in SPLITS},
        "train": train_kw(args) | {"seed": args.seed, "folds": args.folds},
        "grid": rows, "chosen": best["cfg"], "receptive_field_s": cfg.receptive_field(),
        "cv_step_acc": {"temporal": best["cv_step_acc"], "logreg": lr_cv_acc},
        "live_vs_offline_max_abs_diff": live_diff,
        "recognition": rec, "e2e_test": e2e_rows, "model": str(model_path),
    }
    path = Path(args.results_dir) / f"temporal_{args.task}_{args.features}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float))
    print(f"saved {path} and {model_path}")


def _f(x, pct=False, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{100 * x:.1f}" if pct else f"{x:.{nd}f}"


def summary(results_dir: Path) -> None:
    files = sorted(results_dir.glob("temporal_*_*.json"))
    rows = [json.loads(f.read_text()) for f in files]
    lines = ["# Causal temporal step recogniser vs logistic regression (EgoPER, 1 fps)", "",
             "Step accuracy: share of step frames (not background, not error) whose top-1 label is "
             "right, offline per frame probabilities (both models are causal). CV: grouped 5-fold "
             "on training videos. End to end: test split through `egoper.evaluate.evaluate` with "
             "each scorer's default tracker preset (temporal -> untuned, logreg -> tuned "
             "classifier preset; logreg keeps its prototype anomaly score, temporal has none).", "",
             "## Step recognition", "",
             "| Task | Features | Train / val / test videos (missing) | Chosen (layers, width, attn W, stages; RF s) "
             "| CV temporal | CV logreg | Val temporal | Val logreg | Test temporal | Test logreg |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c, rec = r["chosen"], r["recognition"]
        v = r["videos"]
        miss = sum(len(x) for x in r["missing_features"].values())
        lines.append(
            f"| {r['task']} | {r['features']} | {v['training']} / {v['validation']} / {v['test']} ({miss}) "
            f"| {c['layers']}, {c['width']}, {c['attn_window']}, {c['stages']}; {r['receptive_field_s']} "
            f"| {_f(r['cv_step_acc']['temporal'], True)} | {_f(r['cv_step_acc']['logreg'], True)} "
            f"| {_f(rec.get('validation', {}).get('temporal_step_acc'), True)} "
            f"| {_f(rec.get('validation', {}).get('logreg_step_acc'), True)} "
            f"| **{_f(rec['test']['temporal_step_acc'], True)}** | {_f(rec['test']['logreg_step_acc'], True)} |")
    main = [r for r in rows if r["features"] in ("videoclip", "siglip")]
    if main:
        def mean(key, split="test"):
            return float(np.mean([r["recognition"][split][key] for r in main]))
        lines.append(f"| mean ({len(main)} runs) | | | | {_f(float(np.mean([r['cv_step_acc']['temporal'] for r in main])), True)} "
                     f"| {_f(float(np.mean([r['cv_step_acc']['logreg'] for r in main])), True)} "
                     f"| {_f(mean('temporal_step_acc', 'validation'), True)} | {_f(mean('logreg_step_acc', 'validation'), True)} "
                     f"| **{_f(mean('temporal_step_acc'), True)}** | {_f(mean('logreg_step_acc'), True)} |")
    lines += ["", "## End to end on test (SousVision pipeline and tracker)", "",
              "| Task | Features | Recogniser (tracker preset) | Alert P / R / F1 | False alerts /10 min "
              "| Error F1@0.5 | micro AUC | Balanced EDA sweep | Step frame acc (tracker) |",
              "|---|---|---|---|---|---|---|---|---|"]
    names = {"temporal": "temporal (default: untuned)", "logreg": "logreg + anomaly (default: classifier)",
             "temporal_classifier_preset": "temporal (classifier)",
             "logreg_noanomaly_untuned": "logreg, no anomaly (untuned)"}
    for r in rows:
        for k, label in names.items():
            e = r["e2e_test"].get(k)
            if not e:
                continue
            lines.append(
                f"| {r['task']} | {r['features']} | {label} | {_f(e['alert_precision'])} / "
                f"{_f(e['alert_recall'])} / {_f(e['alert_f1'])} | {_f(e['false_alerts_per_10min'], nd=1)} "
                f"| {_f(e['ED_F1@0.5'], True)} | {_f(e['micro_AUC'], True)} "
                f"| {_f(e['EDA_balanced_sweep'], True)} | {_f(e['step_frame_acc'], True)} |")
    lines += ["", "## Alert recall per error type on test (hits / intervals), default presets", "",
              "| Task | Features | Recogniser | Addition | Correction | Modification | Omission | Slip |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for k in ("temporal", "logreg"):
            e = r["e2e_test"].get(k)
            if not e:
                continue
            t = e["per_type_alert_recall"]
            cells = [f"{t[n]['hit']}/{t[n]['total']}" if n in t else "n/a"
                     for n in ("Addition", "Correction", "Modification", "Omission", "Slip")]
            lines.append(f"| {r['task']} | {r['features']} | {k} | " + " | ".join(cells) + " |")
    (results_dir / "temporal_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {results_dir / 'temporal_summary.md'} from {len(rows)} result files")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task")
    ap.add_argument("--features", default="videoclip", help="name used in output files")
    ap.add_argument("--emb-dir", default=None, help="1 fps feature folder (default: by --features)")
    ap.add_argument("--root", default=str(MAIN / "data/EgoPER"), help="has annotation.json")
    ap.add_argument("--split-root", default=str(PROJECT / "G2G2Vid/Dataset/EgoPER"))
    ap.add_argument("--results-dir", default=str(MAIN / "results"))
    ap.add_argument("--model-dir", default=str(MAIN / "artifacts/temporal"))
    ap.add_argument("--layers", type=int, nargs="+", default=[5, 7, 9])
    ap.add_argument("--widths", type=int, nargs="+", default=[64])
    ap.add_argument("--attn", type=int, nargs="+", default=[0, 16])
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--refine-layers", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--smooth", type=float, default=0.15)
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--summary", action="store_true", help="only rebuild temporal_summary.md")
    args = ap.parse_args()
    if not args.summary:
        if not args.task:
            ap.error("--task is required")
        run(args)
    summary(Path(args.results_dir))


if __name__ == "__main__":
    main()
