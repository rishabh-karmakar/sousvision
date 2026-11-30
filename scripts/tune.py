"""Grid search TrackerConfig (and softmax temperatures) without touching the test split.

EgoPER tea's training and validation splits hold only normal videos, so alert F1
cannot be measured on them directly. This script builds a tuning set from them:

* videos are split into folds; for each fold, the scorer (prototypes for
  --scorer hybrid, the logistic regression step classifier for --scorer
  classifier) is refit on the other folds' normal frames, so held out videos are
  never in their own training data;
* each held out video is used three times: as is (any alert is false), with one
  step cut out (an omission, as EgoPER defines it), and with one step's frames
  replayed after the following step (a repeat, EgoPER's "addition").

Every config runs through the same pipeline and metrics as `run_egoper_eval.py`
(`egoper.evaluate.run_video` and `summarize`, from cached embeddings). Objective:
alert F1 (or recall, --objective recall) minus `--fa-penalty` times false alerts
per 10 min, or (--objective min-fa) the fewest false alerts among configs that keep
recall at --min-recall-ratio of the untuned recall. The best config is written to results/tuned_<task>[_classifier].json;
with --report-test it is then evaluated on the test split once, with the scorer
trained on the full training split (prototypes or classifier file).

    python scripts/tune.py --root data/EgoPER --task tea \\
        --emb-dir artifacts/embeddings/siglip-base/tea \\
        --prototypes artifacts/prototypes/tea.npz --report-test
    python scripts/tune.py --root data/EgoPER --task tea --scorer classifier \\
        --emb-dir artifacts/embeddings/siglip-base/tea --objective min-fa \\
        --classifier artifacts/classifiers/tea.joblib --report-test
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper.data import EgoPER, Segment, VideoAnnotation  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, evaluate, run_video, summarize  # noqa: E402
from sousvision.graph import StepGraph  # noqa: E402
from sousvision.scorer import HybridScorer, PrototypeScorer, TextScorer  # noqa: E402
from sousvision.tracker import TrackerConfig  # noqa: E402

ADDITION = 4  # EgoPER action_type for Error_Addition

# Grid. Kept small on purpose: the tuning set is ~135 replays, and settings must
# carry over to recipes taught once in the demo kitchen, not just to tea.
GRID = {
    "ema_alpha": [0.4, 0.6],
    "enter_threshold": [0.3, 0.35, 0.4],
    "min_consecutive": [2, 3],
    "violation_min_prob": [0.5, 0.6, 0.7],
    "skip_prob_per_step": [0.0, 0.1],
    "soft_done_prob": [0.0, 0.1, 0.15, 0.2, 0.25],
    "max_skip_alert": [0, 1, 2],
}
TEMPERATURES = [(0.01, 0.005), (0.02, 0.005), (0.01, 0.0075)]  # (text, prototypes)

# Settings before tuning (Nov 30). Grid points start from these, ties are broken
# toward them and --report-test compares against them, so the search does not
# depend on whatever the current defaults in tracker.py and factory.py are.
UNTUNED = TrackerConfig(ema_alpha=0.6, enter_threshold=0.35, min_consecutive=2,
                        anomaly_threshold=0.8, anomaly_window=3, violation_min_prob=0.6,
                        skip_prob_per_step=0.0, soft_done_prob=0.0, max_skip_alert=0)
UNTUNED_TEMPS = (0.01, 0.005)


# ---------------------------------------------------------------- tuning set
def runs_to_segments(actions: np.ndarray, errors: np.ndarray) -> list[Segment]:
    segs, i = [], 0
    while i < len(actions):
        j = i
        while j < len(actions) and actions[j] == actions[i] and errors[j] == errors[i]:
            j += 1
        segs.append(Segment(float(i), float(j), int(actions[i]), ADDITION if errors[i] else 0))
        i = j
    return segs


def step_runs(actions: np.ndarray, step: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(actions == step)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks] + 1, idx[-1] + 1]
    return list(zip(starts.tolist(), ends.tolist()))


def make_variants(vid: str, embs: np.ndarray, ann: VideoAnnotation, graph: StepGraph,
                  rng: np.random.Generator) -> list[tuple[str, np.ndarray, VideoAnnotation]]:
    """(video id, embeddings, annotation) for: as is, one omission, one repeat."""
    act = ann.frame_actions(1.0)
    n = min(len(embs), len(act))
    embs, act = embs[:n], act[:n]
    err = np.zeros(n, dtype=bool)
    out = [(f"{vid}__normal", embs, VideoAnnotation(f"{vid}__normal", runs_to_segments(act, err)))]

    present = [s for s in graph.ids if (act == s).any()]
    # omission: a step that something later depends on, so the cut is observable
    omit_ok = [s for s in present if graph.descendants(s) & set(present)]
    if omit_ok:
        s = int(rng.choice(omit_ok))
        keep = act != s
        out.append((f"{vid}__omit{s}", embs[keep],
                    VideoAnnotation(f"{vid}__omit{s}", runs_to_segments(act[keep], err[keep]))))

    # repeat: replay a non repeatable step right after the next step's segment
    rep_ok = []
    for s in present:
        if graph.step(s).repeatable:
            continue
        a, b = step_runs(act, s)[0]
        later = [x for x in np.unique(act[b:]) if x > 0 and x != s]
        if later:
            rep_ok.append((s, a, b))
    if rep_ok:
        s, a, b = rep_ok[int(rng.integers(len(rep_ok)))]
        nxt = next(x for x in act[b:] if x > 0 and x != s)
        c = step_runs(act[b:], nxt)[0][1] + b  # end of the next step's first run
        e2 = np.concatenate([embs[:c], embs[a:b], embs[c:]])
        a2 = np.concatenate([act[:c], act[a:b], act[c:]])
        r2 = np.concatenate([err[:c], np.ones(b - a, bool), err[c:]])
        out.append((f"{vid}__rep{s}", e2, VideoAnnotation(f"{vid}__rep{s}", runs_to_segments(a2, r2))))
    return out


@dataclass
class Fold:
    proto: PrototypeScorer | None
    clf: ClassifierScorer | None
    videos: list[tuple[str, np.ndarray, VideoAnnotation]]


class TuneSet:
    """Duck types the bits of EgoPER that `summarize` needs."""

    def __init__(self, task: str, graph: StepGraph, anns: dict[str, VideoAnnotation]):
        self.task, self.graph, self.annotations = task, graph, anns

    def gt_omitted(self, vid: str) -> set[int]:
        return set(self.graph.ids) - self.annotations[vid].observed_steps()

    def task_graph(self) -> StepGraph:
        return self.graph


def build_folds(ds: EgoPER, emb_dir: Path, splits: list[str], n_folds: int, seed: int,
                scorer: str = "hybrid", clf_window: int = 3, clf_C: float = 10.0) -> list[Fold]:
    graph = ds.task_graph()
    labels = [0] + graph.ids
    test = set(ds.split("test"))
    vids = [v for sp in splits for v in ds.split(sp) if (emb_dir / f"{v}.npy").exists()]
    assert not test & set(vids), "test videos must never be used for tuning"
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(vids))
    folds = [[vids[i] for i in order[k::n_folds]] for k in range(n_folds)]
    out = []
    for k, held in enumerate(folds):
        xs, ys, E, Y = [], [], [], []
        for v in vids:
            if v in held:
                continue
            e = np.load(emb_dir / f"{v}.npy").astype(np.float32)
            a = ds.annotations[v]
            lab, err = a.frame_actions(1.0), a.frame_errors(1.0)
            m = min(len(e), len(lab))
            xs.append(e[:m][~err[:m]])
            ys.append(lab[:m][~err[:m]])
            y = lab[:m].copy()
            y[err[:m]] = -1  # error frames and unknown actions (-1) are left out of fitting
            E.append(e[:m])
            Y.append(y)
        proto = clf = None
        if scorer == "classifier":
            clf = ClassifierScorer.fit(labels, E, Y, window=clf_window, C=clf_C)
        else:
            proto = PrototypeScorer.fit(labels, np.concatenate(xs), np.concatenate(ys), k=2)
        videos = []
        for v in held:
            videos += make_variants(v, np.load(emb_dir / f"{v}.npy").astype(np.float32),
                                    ds.annotations[v], graph, rng)
        out.append(Fold(proto, clf, videos))
        print(f"[tune] fold {k}: {len(held)} videos -> {len(videos)} replays")
    return out


# ---------------------------------------------------------------- scoring
class MemoScorer:
    """Caches probs and anomaly per frame so the grid only reruns the tracker."""

    def __init__(self, inner):
        self.inner, self.labels = inner, inner.labels
        self._p: dict[bytes, np.ndarray] = {}
        self._a: dict[tuple[bytes, int], float | None] = {}

    def probs(self, emb):
        k = emb.tobytes()
        if k not in self._p:
            self._p[k] = self.inner.probs(emb)
        return self._p[k]

    def anomaly(self, emb, label):
        k = (emb.tobytes(), label)
        if k not in self._a:
            self._a[k] = self.inner.anomaly(emb, label)
        return self._a[k]


class PooledMemo:
    """Precomputed probs for a scorer with causal pooling (ClassifierScorer). The
    probs at a tick depend only on the last `window` frames since reset(), so rows
    are keyed by the hashes of those frames; a miss is computed from the buffer."""

    def __init__(self, inner: ClassifierScorer, videos):
        self.inner, self.labels, self.w = inner, inner.labels, max(inner.window, 1)
        self._p: dict[tuple, np.ndarray] = {}
        self._a: dict[tuple[int, int], float | None] = {}
        self._keys: deque[int] = deque(maxlen=self.w)
        self._buf: deque[np.ndarray] = deque(maxlen=self.w)
        for _, embs, _ in videos:
            P = inner.probs_batch(embs)
            hs = [hash(e.tobytes()) for e in embs]
            for t in range(len(embs)):
                self._p[tuple(hs[max(0, t - self.w + 1):t + 1])] = P[t]

    def reset(self) -> None:
        self._keys.clear()
        self._buf.clear()

    def probs(self, emb):
        self._keys.append(hash(emb.tobytes()))
        self._buf.append(emb)
        k = tuple(self._keys)
        if k not in self._p:
            self._p[k] = self.inner.probs_batch(np.stack(self._buf))[-1]
        return self._p[k]

    def anomaly(self, emb, label):
        k = (hash(emb.tobytes()), label)
        if k not in self._a:
            self._a[k] = self.inner.anomaly(emb, label)
        return self._a[k]


def text_label_embs(graph: StepGraph, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    from sousvision.factory import build_encoder
    embs = TextScorer.from_graph(graph, build_encoder("siglip")).label_embs
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, embs)
    return embs


def score(res: dict, fa_penalty: float, objective: str = "f1") -> float:
    """f1: alert F1 - penalty * FA/10 min. recall: alert recall - penalty * FA/10 min.
    Precision, and so F1, depends on how many errors the replays contain (here at
    most one per replay, while EgoPER error videos hold several); recall and the
    false alert rate do not, so "recall" transfers better across error densities."""
    key = "alert_f1" if objective == "f1" else "alert_recall"
    v = res["live"][key]
    v = 0.0 if v != v else v
    return v - fa_penalty * res["live"]["false_alerts_per_10min"]


def run_config(folds, scorers, graph, task, tcfg, cfg) -> dict:
    per_video, anns = [], {}
    for fold, sc in zip(folds, scorers):
        for vid, embs, ann in fold.videos:
            anns[vid] = ann
            gt_om = set(graph.ids) - ann.observed_steps()
            per_video.append(run_video(graph, sc, embs, ann, cfg, tcfg, gt_omitted=gt_om))
    return summarize(per_video, TuneSet(task, graph, anns), graph, cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="tea")
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--splits", default="validation,training",
                    help="normal video splits to tune on (never test)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fa-penalty", type=float, default=0.05,
                    help="objective = alert F1 - this * false alerts per 10 min")
    ap.add_argument("--objective", default="f1", choices=["f1", "recall", "min-fa"],
                    help="f1 or recall, minus --fa-penalty * false alerts per 10 min; "
                         "min-fa: fewest false alerts with recall >= --min-recall-ratio "
                         "x the untuned recall")
    ap.add_argument("--min-recall-ratio", type=float, default=0.9)
    ap.add_argument("--tie-tol", type=float, default=0.01,
                    help="configs within this of the best objective count as tied")
    ap.add_argument("--scorer", default="hybrid", choices=["hybrid", "classifier"])
    ap.add_argument("--clf-window", type=int, default=3, help="classifier pooling window (s)")
    ap.add_argument("--clf-C", type=float, default=10.0, help="classifier inverse regularisation")
    ap.add_argument("--classifier", default=None,
                    help="classifier trained on the training split, for --report-test")
    ap.add_argument("--w-text", type=float, default=0.3)
    ap.add_argument("--text-embs", default=None,
                    help="cached SigLIP text label embeddings (built once if missing)")
    ap.add_argument("--prototypes", default=None, help="training prototypes, for --report-test")
    ap.add_argument("--report-test", action="store_true",
                    help="after choosing, evaluate the chosen config on the test split once")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if "test" in args.splits.split(","):
        sys.exit("refusing to tune on the test split")

    ds = EgoPER(args.root, args.task)
    graph = ds.task_graph()
    labels = [0] + graph.ids
    emb_dir = Path(args.emb_dir)
    clf_mode = args.scorer == "classifier"
    t_embs = None if clf_mode else text_label_embs(
        graph, Path(args.text_embs or ROOT / "artifacts/text_embs" / f"{args.task}_siglip-base.npy"))
    folds = build_folds(ds, emb_dir, args.splits.split(","), args.folds, args.seed,
                        args.scorer, args.clf_window, args.clf_C)
    cfg = EvalConfig()

    keys = list(GRID)
    combos = list(itertools.product(*GRID.values()))
    rows, t0 = [], time.time()
    # the classifier outputs probabilities directly: no temperature sweep
    for tt, tp in ([(None, None)] if clf_mode else TEMPERATURES):
        scorers = []
        for f in folds:
            if clf_mode:
                scorers.append(PooledMemo(f.clf, f.videos))
                continue
            proto = PrototypeScorer(f.proto.labels, f.proto.protos, f.proto.stats, tp)
            scorers.append(MemoScorer(HybridScorer(TextScorer(labels, t_embs, tt), proto, args.w_text)))
        for combo in combos:
            tcfg = replace(UNTUNED, **dict(zip(keys, combo)))
            res = run_config(folds, scorers, graph, args.task, tcfg, cfg)
            row = {"text_temperature": tt, "proto_temperature": tp, **tcfg.to_dict(),
                   "objective": score(res, args.fa_penalty, args.objective),
                   **{k: res["live"][k] for k in ("alert_f1", "alert_precision", "alert_recall",
                                                   "false_alerts_per_10min", "step_frame_acc")},
                   "omission_IoU": res["egoper"]["omission_IoU"], "EDA": res["egoper"]["EDA"]}
            rows.append(row)
        print(f"[tune] temperatures {tt}/{tp}: {len(rows)} configs, {time.time() - t0:.0f} s")

    # Near ties go to the config closest to the untuned settings: differences of
    # --tie-tol are within the noise of ~135 replays, and fewer changes carry over
    # more safely to recipes taught once in another kitchen.
    def dist(r):
        d = sum(r[k] != getattr(UNTUNED, k) for k in keys)
        if not clf_mode:
            d += (r["text_temperature"] != UNTUNED_TEMPS[0]) + (r["proto_temperature"] != UNTUNED_TEMPS[1])
        return d
    baseline = next(r for r in rows if dist(r) == 0)
    if args.objective == "min-fa":
        # fewer false alerts without losing real ones: minimise FA/10 min among
        # configs that keep recall >= --min-recall-ratio x the untuned recall
        floor = args.min_recall_ratio * baseline["alert_recall"]
        for r in rows:
            r["objective"] = (-r["false_alerts_per_10min"] if r["alert_recall"] >= floor
                              else -1e9)
    rows.sort(key=lambda r: (-round(r["objective"], 6), dist(r)))
    top_obj = rows[0]["objective"]
    best = min((r for r in rows if r["objective"] >= top_obj - args.tie_tol),
               key=lambda r: (dist(r), -r["objective"]))
    chosen = replace(UNTUNED, **{k: best[k] for k in keys})
    print("\n[tune] top 5:")
    for r in rows[:5]:
        print("  " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    print("[tune] chosen: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                          for k, v in best.items()}))
    print("[tune] untuned: " + json.dumps({k: round(baseline[k], 3) for k in
                                                ("objective", "alert_f1", "false_alerts_per_10min")}))

    out = {
        "task": args.task,
        "scorer": args.scorer,
        "protocol": {"splits": args.splits, "folds": args.folds, "seed": args.seed,
                     "objective": args.objective, "fa_penalty": args.fa_penalty,
                     "min_recall_ratio": args.min_recall_ratio,
                     "tie_tol": args.tie_tol, "n_replays": sum(len(f.videos) for f in folds),
                     "grid": GRID,
                     **({"classifier_window": args.clf_window, "classifier_C": args.clf_C}
                        if clf_mode else {"w_text": args.w_text, "temperatures": TEMPERATURES})},
        "tracker": chosen.to_dict(),
        **({} if clf_mode else {"text_temperature": best["text_temperature"],
                                "proto_temperature": best["proto_temperature"]}),
        "tuning_best": best,
        "tuning_untuned": baseline,
        "top": rows[:20],
    }
    if args.report_test:
        need = "classifier" if clf_mode else "prototypes"
        if not getattr(args, need):
            sys.exit(f"--report-test needs --{need} (trained on the training split)")
        proto = None if clf_mode else PrototypeScorer.load(args.prototypes)
        test = {}
        for name, tc, tt, tp in [("untuned", UNTUNED, *UNTUNED_TEMPS),
                                 ("tuned", chosen, best["text_temperature"], best["proto_temperature"])]:
            if clf_mode:
                sc = ClassifierScorer.load(args.classifier)
            else:
                sc = HybridScorer(TextScorer(labels, t_embs, tt),
                                  PrototypeScorer(proto.labels, proto.protos, proto.stats, tp),
                                  args.w_text)
            res = evaluate(ds, sc, emb_dir, "test", cfg, tc, graph=graph)
            test[name] = {"egoper": res["egoper"], "live": res["live"]}
            print(f"[test] {name}: " + json.dumps({k: round(res['live'][k], 3) for k in
                  ("alert_f1", "alert_precision", "alert_recall", "false_alerts_per_10min",
                   "step_frame_acc")} | {"EDA": round(res["egoper"]["EDA"], 3),
                                         "omission_IoU": round(res["egoper"]["omission_IoU"], 3)}))
        out["test"] = test
    suffix = "_classifier" if clf_mode else ""
    path = Path(args.out or ROOT / "results" / f"tuned_{args.task}{suffix}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float))
    path.with_name(path.stem + "_grid.json").write_text(json.dumps(rows, default=float))
    print(f"saved {path} (full grid in {path.stem}_grid.json)")


if __name__ == "__main__":
    main()
