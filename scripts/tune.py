"""Grid search TrackerConfig and softmax temperatures without touching the test split.

EgoPER tea's training and validation splits hold only normal videos, so alert F1
cannot be measured on them directly. This script builds a tuning set from them:

* videos are split into folds; for each fold, prototypes are refit on the other
  folds' normal frames, so held out videos are never in their own prototypes;
* each held out video is used three times: as is (any alert is false), with one
  step cut out (an omission, as EgoPER defines it), and with one step's frames
  replayed after the following step (a repeat, EgoPER's "addition").

Every config runs through the same pipeline and metrics as `run_egoper_eval.py`
(`egoper.evaluate.run_video` and `summarize`, from cached embeddings). Objective:
alert F1 minus `--fa-penalty` times false alerts per 10 min. The best config is
written to results/tuned_<task>.json; with --report-test it is then evaluated on
the test split once, with the official training prototypes.

    python scripts/tune.py --root data/EgoPER --task tea \\
        --emb-dir artifacts/embeddings/siglip-base/tea \\
        --prototypes artifacts/prototypes/tea.npz --report-test
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
    proto: PrototypeScorer
    videos: list[tuple[str, np.ndarray, VideoAnnotation]]


class TuneSet:
    """Duck types the bits of EgoPER that `summarize` needs."""

    def __init__(self, task: str, graph: StepGraph, anns: dict[str, VideoAnnotation]):
        self.task, self.graph, self.annotations = task, graph, anns

    def gt_omitted(self, vid: str) -> set[int]:
        return set(self.graph.ids) - self.annotations[vid].observed_steps()

    def task_graph(self) -> StepGraph:
        return self.graph


def build_folds(ds: EgoPER, emb_dir: Path, splits: list[str], n_folds: int, seed: int) -> list[Fold]:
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
        xs, ys = [], []
        for v in vids:
            if v in held:
                continue
            e = np.load(emb_dir / f"{v}.npy").astype(np.float32)
            a = ds.annotations[v]
            lab, err = a.frame_actions(1.0), a.frame_errors(1.0)
            m = min(len(e), len(lab))
            xs.append(e[:m][~err[:m]])
            ys.append(lab[:m][~err[:m]])
        proto = PrototypeScorer.fit(labels, np.concatenate(xs), np.concatenate(ys), k=2)
        videos = []
        for v in held:
            videos += make_variants(v, np.load(emb_dir / f"{v}.npy").astype(np.float32),
                                    ds.annotations[v], graph, rng)
        out.append(Fold(proto, videos))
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
    ap.add_argument("--objective", default="f1", choices=["f1", "recall"],
                    help="f1 or recall, minus --fa-penalty * false alerts per 10 min")
    ap.add_argument("--tie-tol", type=float, default=0.01,
                    help="configs within this of the best objective count as tied")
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
    t_embs = text_label_embs(graph, Path(args.text_embs or
                                         ROOT / "artifacts/text_embs" / f"{args.task}_siglip-base.npy"))
    folds = build_folds(ds, emb_dir, args.splits.split(","), args.folds, args.seed)
    cfg = EvalConfig()

    keys = list(GRID)
    combos = list(itertools.product(*GRID.values()))
    rows, t0 = [], time.time()
    for tt, tp in TEMPERATURES:
        scorers = []
        for f in folds:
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
        return sum(r[k] != getattr(UNTUNED, k) for k in keys) + \
            (r["text_temperature"] != UNTUNED_TEMPS[0]) + (r["proto_temperature"] != UNTUNED_TEMPS[1])
    rows.sort(key=lambda r: (-round(r["objective"], 6), dist(r)))
    top_obj = rows[0]["objective"]
    best = min((r for r in rows if r["objective"] >= top_obj - args.tie_tol),
               key=lambda r: (dist(r), -r["objective"]))
    baseline = next(r for r in rows if dist(r) == 0)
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
        "protocol": {"splits": args.splits, "folds": args.folds, "seed": args.seed,
                     "objective": args.objective, "fa_penalty": args.fa_penalty, "tie_tol": args.tie_tol, "w_text": args.w_text,
                     "n_replays": sum(len(f.videos) for f in folds),
                     "grid": GRID, "temperatures": TEMPERATURES},
        "tracker": chosen.to_dict(),
        "text_temperature": best["text_temperature"],
        "proto_temperature": best["proto_temperature"],
        "tuning_best": best,
        "tuning_untuned": baseline,
        "top": rows[:20],
    }
    if args.report_test:
        if not args.prototypes:
            sys.exit("--report-test needs --prototypes (the training prototypes)")
        proto = PrototypeScorer.load(args.prototypes)
        test = {}
        for name, tc, tt, tp in [("untuned", UNTUNED, *UNTUNED_TEMPS),
                                 ("tuned", chosen, best["text_temperature"], best["proto_temperature"])]:
            sc = HybridScorer(TextScorer(labels, t_embs, tt),
                              PrototypeScorer(proto.labels, proto.protos, proto.stats, tp), args.w_text)
            res = evaluate(ds, sc, emb_dir, "test", cfg, tc, graph=graph)
            test[name] = {"egoper": res["egoper"], "live": res["live"]}
            print(f"[test] {name}: " + json.dumps({k: round(res['live'][k], 3) for k in
                  ("alert_f1", "alert_precision", "alert_recall", "false_alerts_per_10min",
                   "step_frame_acc")} | {"EDA": round(res["egoper"]["EDA"], 3),
                                         "omission_IoU": round(res["egoper"]["omission_IoU"], 3)}))
        out["test"] = test
    path = Path(args.out or ROOT / "results" / f"tuned_{args.task}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float))
    path.with_name(path.stem + "_grid.json").write_text(json.dumps(rows, default=float))
    print(f"saved {path} (full grid in {path.stem}_grid.json)")


if __name__ == "__main__":
    main()
