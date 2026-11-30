"""Within-step mistake detection from GTG2Vid's error description text features.

For each EgoPER task:

1. builds a private EgoPER root (annotation.json + GTG2Vid's official splits) and
   1 fps VideoCLIP folders (row i = 10 fps row round(i * 10)) under
   artifacts/error_text/, unless they exist;
2. on training + validation videos only (all normal), grouped CV: the step
   classifier is refit on the other folds and the held out frames are scored as
   live. The score variant is picked by a normal-only proxy (AUC of a frame scored
   under a wrong step vs its own step), then the quantile and slope of the
   calibration by the anomaly alert budget (default 2 per 10 min), as in
   scripts/calibrate_anomaly.py. An exact pipeline replay of the held out folds
   checks the alert rate. Test is never used for any choice;
3. evaluates on test once with the egoper.evaluate code (run_video + summarize,
   i.e. evaluate() keeping the per frame scores) and the default (classifier)
   tracker preset: realistic (classifier steps), upper bound (ground truth
   steps), the VideoCLIP classifier baseline with its prototype anomaly
   (calibrated the same way, and uncalibrated), plus error type recognition
   (GTG2Vid's EAcc and w-F1@0) and, as a labelled ablation, the other variants;
4. writes results/error_text_<task>.json; --summary writes
   results/error_text_summary.md from all task files.

    python scripts/eval_error_text.py --task tea
    python scripts/eval_error_text.py --task all --summary
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper import metrics as M  # noqa: E402
from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, run_video, summarize  # noqa: E402
from sousvision.error_text import (VARIANTS, Calibration, ErrorTextBank,  # noqa: E402
                                   ErrorTextDetector, ErrorTextScorer, OracleStepScorer,
                                   causal_max_filter, er_metrics, segment_type_accuracy,
                                   with_one_hot)
from sousvision.features import export_folder  # noqa: E402
from sousvision.tracker import EventType, TrackerConfig  # noqa: E402

TASKS = ["quesadilla", "oatmeal", "pinwheels", "coffee", "tea"]
SLOPES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
QUANTILES = [0.90, 0.95, 0.98]
CANDIDATES = ["joint_max", "joint_mean", "diff_max", "diff_mean", "err_max"]  # use error text
PUBLISHED = {  # GTG2Vid ICCV 2025 Table 3, ED F1@.5 mean (GTG2Vid, EgoPED)
    "quesadilla": (31.5, 27.7), "oatmeal": (47.4, 21.1), "pinwheels": (23.3, 19.6),
    "coffee": (18.6, 9.2), "tea": (44.2, 35.1)}
# GTG2Vid ER table, w-F1@0 (text: "31.7%, 31.3%, 17.8%, and 22.1%"); coffee's cell
# and tea's EAcc did not extract cleanly from the PDF, so they are left out.
PUBLISHED_WF1 = {"quesadilla": 31.7, "oatmeal": 31.3, "pinwheels": 17.8, "tea": 22.1}


# ---------------- data ----------------

def prepare(task: str, gtg_root: Path, ann_src: Path, work: Path) -> tuple[EgoPER, Path, ErrorTextBank]:
    root = work / "root"
    (root / task).mkdir(parents=True, exist_ok=True)
    if not (root / "annotation.json").exists():
        shutil.copy2(ann_src, root / "annotation.json")
    src = gtg_root / task
    for s in ("training", "validation", "test"):
        ids = (src / f"{s}.txt").read_text().split()
        (root / task / f"{s}.txt").write_text("\n".join(ids) + "\n")
    ds = EgoPER(root, task)
    emb = work / "videoclip_1fps" / task
    if not emb.exists() or not any(emb.glob("*.npy")):
        anns = ds.annotations
        export_folder(src / f"{task}_videoclip_timesformer_256" / "vc_v_features_10fps", emb, 1.0, 10.0,
                      lambda v: anns[v].n_frames(10) if v in anns else None)
    bank = ErrorTextBank.load(
        src / f"{task}_videoclip_timesformer_normal_256" / "vc_normal_action_features",
        src / f"{task}_videoclip_timesformer_gpt4omini-error_256" / "vc_chatgpt4omini_error_features")
    return ds, emb, bank


def load_videos(ds: EgoPER, emb: Path, vids: list[str]):
    out = []
    for v in vids:
        f = emb / f"{v}.npy"
        if not f.exists():
            continue
        e = np.load(f).astype(np.float32)
        ann = ds.annotations[v]
        y = ann.frame_actions(1.0)
        y[ann.frame_errors(1.0)] = -1
        n = min(len(e), len(y))
        out.append((v, e[:n], y[:n]))
    return out


def frame_types(ann, n: int) -> np.ndarray:
    out = np.zeros(n, int)
    for s in ann.segments:
        if s.is_error:
            out[int(s.start): min(int(s.end), n)] = s.action_type
    return out


# ---------------- scorers ----------------

class ProtoCalScorer:
    """Baseline: the classifier's prototype anomaly z score through a Calibration."""

    def __init__(self, clf: ClassifierScorer, calib: Calibration):
        self.clf, self.calib, self.labels = clf, calib, clf.labels

    def reset(self):
        self.clf.reset()

    def probs(self, emb):
        return self.clf.probs(emb)

    def anomaly(self, emb, label):
        z = self.clf.proto.z_score(emb, label)
        return None if z is None else float(self.calib.anomaly(z, label))


def fit_classifier(labels, vids, C, window):
    return ClassifierScorer.fit(labels, [v[1] for v in vids], [v[2] for v in vids], window=window, C=C)


def proto_z(clf: ClassifierScorer, e, guess):
    zs = [clf.proto.z_score(x, g) if g > 0 else None for x, g in zip(e, guess)]
    return np.array([np.nan if z is None else z for z in zs], float)


# ---------------- calibration on normal videos ----------------

def simulate_alerts(guess, a, window=3, thr=0.8) -> int:
    """Once per run of the same non background guess, when the window mean >= thr."""
    n, i = 0, 0
    while i < len(guess):
        j = i
        while j < len(guess) and guess[j] == guess[i]:
            j += 1
        if guess[i] > 0:
            seg = a[i:j]
            for t in range(window - 1, len(seg)):
                if np.nanmean(seg[t - window + 1: t + 1]) >= thr:
                    n += 1
                    break
        i = j
    return n


def choose_calibration(raws, guesses, minutes10, budget, thr, window):
    """Most sensitive (share of held out normal frames whose own anomaly reaches the
    alert threshold, i.e. the lowest alert level) quantile and slope within budget."""
    allr, allg = np.concatenate(raws), np.concatenate(guesses)
    rows, best = [], None
    for q in QUANTILES:
        for a in SLOPES:
            cal = Calibration.fit(allr, allg, q, a)
            n, hot, tot = 0, 0, 0
            for r, g in zip(raws, guesses):
                an = cal.anomaly_frames(r, g)
                n += simulate_alerts(g, an, window, thr)
                ok = np.isfinite(an)
                hot += int((an[ok] >= thr).sum())
                tot += int(ok.sum())
            row = {"quantile": q, "slope": a, "alerts_per_10min": n / minutes10,
                   "share_frames_at_alert_level": hot / max(tot, 1)}
            rows.append(row)
            if row["alerts_per_10min"] <= budget and (
                    best is None or row["share_frames_at_alert_level"] > best["share_frames_at_alert_level"] + 1e-12):
                best = row
    if best is None:
        best = min(rows, key=lambda r: r["alerts_per_10min"])
        best = dict(best, note="no setting met the budget; quietest used")
    return Calibration.fit(allr, allg, best["quantile"], best["slope"]), best, rows


def proxy_auc(det_by_variant, held, rng):
    """Normal-only proxy for discrimination: each held out step frame scored under its
    own step (negative) and under a random other step (positive)."""
    from sklearn.metrics import roc_auc_score
    out = {}
    for name, det in det_by_variant.items():
        neg, pos = [], []
        for _, e, y in held:
            steps = det.steps
            m = y > 0
            if not m.any():
                continue
            r_own, _ = det.score_video(e, np.where(m, y, 0))
            wrong = np.array([rng.choice([s for s in steps if s != k]) if k > 0 else 0 for k in y])
            r_wrong, _ = det.score_video(e, wrong)
            neg.append(r_own[m])
            pos.append(r_wrong[m])
        neg, pos = np.concatenate(neg), np.concatenate(pos)
        out[name] = float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))
    return out


def anomaly_alert_rate(per_video, total_s):
    n_anom = sum(1 for v in per_video for e in v["events"] if e.get("type") == EventType.ANOMALY.value)
    n_all = len([a for v in per_video for a in v["alerts"]])
    return {"anomaly_alerts_per_10min": n_anom / (total_s / 600), "all_alerts_per_10min": n_all / (total_s / 600)}


# ---------------- evaluation ----------------

def run_split(ds, graph, scorer, items, cfg, tcfg, gt_steps=False):
    """evaluate() with the per frame outputs kept. items: (vid, emb, y)."""
    per_video = []
    for vid, e, _ in items:
        x = e
        if gt_steps:
            x = with_one_hot(e, ds.annotations[vid].frame_actions(1.0), scorer.labels)
        per_video.append(run_video(graph, scorer, x, ds.annotations[vid], cfg, tcfg, None,
                                   ds.gt_omitted(vid)))
    return per_video, summarize(per_video, ds, graph, cfg)


def compact(res: dict) -> dict:
    e, lv = res["egoper"], res["live"]
    return {
        "ED_F1@0.5_normal": e["ED_F1@0.5_normal"], "ED_F1@0.5_error": e["ED_F1@0.5_error"],
        "ED_F1@0.5_mean": e["ED_F1@0.5"], "ED_F1@0.5_ci95": e["ED_F1@0.5_ci95"],
        "EDA_balanced": e["EDA_balanced"], "EDA_balanced_ci95": e["EDA_balanced_ci95"],
        "EDA_balanced_sweep": e["EDA_balanced_sweep"], "micro_AUC": e["micro_AUC"],
        "micro_AUC_ci95": e["micro_AUC_ci95"], "alert_precision": lv["alert_precision"],
        "alert_recall": lv["alert_recall"], "alert_f1": lv["alert_f1"],
        "alert_f1_ci95": lv["alert_f1_ci95"], "false_alerts_per_10min": lv["false_alerts_per_10min"],
        "step_frame_acc": lv["step_frame_acc"], "decide_ms_p50": lv["decide_ms_p50"],
        "per_type": res["per_type"]}


def er_block(ds, per_video, history, thr):
    gt, pred, raw_types, naive = [], [], [], []
    for v, h in zip(per_video, history):
        n = v["n_frames"]
        g = frame_types(ds.annotations[v["video_id"]], n)
        flagged = v["score"][:n] >= thr
        t = np.array(h["type"][:n], int)
        gt.append(g)
        raw_types.append(t)
        pred.append(causal_max_filter(t, flagged, 3))
        naive.append(np.where(flagged, 1, 0))
    return {"end_to_end": er_metrics(gt, pred),
            "naive_modification_on_same_flags": er_metrics(gt, naive),
            "given_gt_error_segments": segment_type_accuracy(gt, raw_types)}


def task_main(args, task):
    t0 = time.time()
    work = REPO / "artifacts" / "error_text"
    ds, emb, bank = prepare(task, Path(args.gtg_root), Path(args.annotation), work)
    graph = ds.task_graph()
    labels = [0] + graph.ids
    assert set(graph.ids) <= set(bank.normal), (graph.ids, sorted(bank.normal))
    cfg = EvalConfig()
    tcfg = TrackerConfig.for_scorer("classifier")  # the default preset
    thr_alert, w_alert = tcfg.anomaly_threshold, tcfg.anomaly_window
    normal = load_videos(ds, emb, ds.split("training") + ds.split("validation"))
    test = load_videos(ds, emb, ds.split("test"))
    print(f"[{task}] {len(normal)} normal train+val videos with features, {len(test)} test")

    # step classifier C by grouped CV accuracy on normal videos
    folds = np.arange(len(normal)) % args.folds
    acc = {}
    for C in (1.0, 10.0):
        hit = tot = 0
        for k in range(args.folds):
            tr = [normal[i] for i in range(len(normal)) if folds[i] != k]
            clf = ClassifierScorer.fit(labels, [v[1] for v in tr], [v[2] for v in tr],
                                       window=args.window, C=C, with_anomaly=False)
            for i in np.flatnonzero(folds == k):
                _, e, y = normal[i]
                g = np.array(labels)[clf.probs_batch(e).argmax(1)]
                hit += int((g[y > 0] == y[y > 0]).sum())
                tot += int((y > 0).sum())
        acc[C] = hit / tot
    C = max(acc, key=acc.get)
    print(f"[{task}] step classifier C={C} (CV step acc {acc})")

    # held out scores per fold
    dets = {v: ErrorTextDetector(bank, v, args.window) for v in VARIANTS}
    held = {v: {"raw": [], "guess": [], "raw_gt": [], "gt": []} for v in VARIANTS}
    held_z, fold_models, held_items = [], {}, []
    for k in range(args.folds):
        tr = [normal[i] for i in range(len(normal)) if folds[i] != k]
        clf = fit_classifier(labels, tr, C, args.window)
        fold_models[k] = clf
        for i in np.flatnonzero(folds == k):
            vid, e, y = normal[i]
            held_items.append(normal[i])
            g = np.array(labels)[clf.probs_batch(e).argmax(1)]
            for v, det in dets.items():
                r, _ = det.score_video(e, g)
                rg, _ = det.score_video(e, np.maximum(y, 0))
                held[v]["raw"].append(r)
                held[v]["guess"].append(g)
                held[v]["raw_gt"].append(rg)
                held[v]["gt"].append(np.maximum(y, 0))
            held_z.append(proto_z(clf, e, g))
    minutes10 = sum(len(x[1]) for x in held_items) / 600.0

    proxy = proxy_auc({v: dets[v] for v in VARIANTS}, held_items, np.random.default_rng(0))
    variant = args.variant or max(CANDIDATES, key=lambda v: proxy[v])
    print(f"[{task}] proxy AUC {json.dumps({k: round(x, 3) for k, x in proxy.items()})} -> {variant}")

    calibs = {}
    for v in VARIANTS:
        calibs[v] = choose_calibration(held[v]["raw"], held[v]["guess"], minutes10, args.fa_budget,
                                       thr_alert, w_alert)
    cal_gt = choose_calibration(held[variant]["raw_gt"], held[variant]["gt"], minutes10, args.fa_budget,
                                thr_alert, w_alert)
    cal_proto = choose_calibration(held_z, held[variant]["guess"], minutes10, args.fa_budget,
                                   thr_alert, w_alert)
    print(f"[{task}] chosen calibration {calibs[variant][1]}; baseline {cal_proto[1]}")

    # exact check: replay held out folds through the pipeline with the chosen settings
    cv_runs = {}
    for name, make in {
        "error_text": lambda clf: ErrorTextScorer(clf, dets[variant], calibs[variant][0]),
        "baseline_cal": lambda clf: ProtoCalScorer(clf, cal_proto[0]),
    }.items():
        pv = []
        for k in range(args.folds):
            sc = make(fold_models[k])
            for i in np.flatnonzero(folds == k):
                vid, e, _ = normal[i]
                pv.append(run_video(graph, sc, e, ds.annotations[vid], cfg, tcfg, None, ds.gt_omitted(vid)))
        cv_runs[name] = anomaly_alert_rate(pv, sum(v["n_frames"] for v in pv))
    print(f"[{task}] CV replay on normal videos: {cv_runs}")

    # final models on all normal train + val videos; one look at test
    clf = fit_classifier(labels, normal, C, args.window)
    out = {"task": task, "n_test_videos": len(test), "n_normal_trainval_videos": len(normal),
           "step_classifier": {"C": C, "window": args.window, "cv_step_acc": acc},
           "variant": variant, "proxy_auc": proxy,
           "calibration": {"chosen": calibs[variant][1], "calib": calibs[variant][0].to_dict(),
                           "sweep": calibs[variant][2], "gt_steps": cal_gt[1],
                           "baseline_proto": cal_proto[1]},
           "cv_replay_normal": cv_runs, "fa_budget_per_10min": args.fa_budget,
           "tracker_preset": "classifier (default)", "published_GTG2Vid_EgoPED_ED_F1": PUBLISHED[task],
           "published_GTG2Vid_wF1@0": PUBLISHED_WF1.get(task), "runs": {}}

    sc = ErrorTextScorer(clf, dets[variant], calibs[variant][0])
    pv, res = run_split(ds, graph, sc, test, cfg, tcfg)
    out["runs"]["error_text"] = compact(res) | {"error_recognition": er_block(ds, pv, sc.history, cfg.error_threshold)}

    sc = ErrorTextScorer(OracleStepScorer(labels, emb_dim(test)), dets[variant], cal_gt[0])
    pv, res = run_split(ds, graph, sc, test, cfg, tcfg, gt_steps=True)
    out["runs"]["error_text_gt_steps"] = compact(res) | {"error_recognition": er_block(ds, pv, sc.history, cfg.error_threshold)}

    _, res = run_split(ds, graph, ProtoCalScorer(clf, cal_proto[0]), test, cfg, tcfg)
    out["runs"]["baseline_classifier_cal"] = compact(res)
    clf.reset()
    _, res = run_split(ds, graph, clf, test, cfg, tcfg)
    out["runs"]["baseline_classifier_uncal"] = compact(res)
    _, res = run_split(ds, graph, clf, test, EvalConfig(use_anomaly=False), tcfg)
    out["runs"]["graph_only"] = compact(res)

    if not args.no_ablation:  # every variant on test, NOT used for any choice
        abl = {}
        for v in VARIANTS:
            if v == variant:
                continue
            sc = ErrorTextScorer(clf, dets[v], calibs[v][0])
            pv, res = run_split(ds, graph, sc, test, cfg, tcfg)
            abl[v] = {k: compact(res)[k] for k in ("ED_F1@0.5_mean", "ED_F1@0.5_error", "EDA_balanced",
                                                    "micro_AUC", "alert_f1", "false_alerts_per_10min")}
            abl[v]["calibration"] = calibs[v][1]
        out["ablation_variants_test_not_used_for_selection"] = abl

    out["runtime_s"] = time.time() - t0
    path = REPO / "results" / f"error_text_{task}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float))
    r = out["runs"]
    for name in r:
        x = r[name]
        print(f"[{task}] {name:28s} ED F1 N/E/mean {x['ED_F1@0.5_normal']*100:5.1f} {x['ED_F1@0.5_error']*100:5.1f} "
              f"{x['ED_F1@0.5_mean']*100:5.1f}  balEDA {x['EDA_balanced']*100:5.1f}  AUC {x['micro_AUC']*100:5.1f}  "
              f"alert P/R/F1 {x['alert_precision']:.2f}/{x['alert_recall']:.2f}/{x['alert_f1']:.2f}  "
              f"FA/10min {x['false_alerts_per_10min']:.1f}")
    print(f"saved {path} ({out['runtime_s']:.0f} s)")


def emb_dim(items):
    return items[0][1].shape[1]


# ---------------- summary ----------------

def pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}"


def summary(tasks):
    rows = {t: json.loads((REPO / "results" / f"error_text_{t}.json").read_text())
            for t in tasks if (REPO / "results" / f"error_text_{t}.json").exists()}
    L = ["# Error description text detector (GTG2Vid ERM idea, causal) on EgoPER", "",
         "Generated by `scripts/eval_error_text.py --summary`. Test split, one look per task; variant, "
         "quantile and slope chosen on training + validation normal videos only (grouped CV, at most "
         f"{next(iter(rows.values()))['fa_budget_per_10min']:g} anomaly alerts per 10 min). Default (classifier) "
         "tracker preset. Features: GTG2Vid's 256-d VideoCLIP, 1 fps (10 fps row round(t*10)), 3 s causal pooling.",
         "", "Runs: **text** = error text anomaly with the VideoCLIP step classifier (realistic, live); "
         "**text GT** = same with ground truth steps (upper bound on recognition); **clf cal** = the VideoCLIP "
         "classifier baseline with its prototype anomaly calibrated by the same protocol; **clf uncal** = "
         "prototype anomaly uncalibrated; **graph** = no anomaly.", ""]
    names = [("error_text", "text"), ("error_text_gt_steps", "text GT"),
             ("baseline_classifier_cal", "clf cal"), ("baseline_classifier_uncal", "clf uncal"),
             ("graph_only", "graph")]
    L += ["## Error detection (ED F1@0.5 N / E / mean, balanced EDA, micro AUC)", "",
          "| task | run | N | E | mean [95% CI] | bal. EDA | AUC | GTG2Vid | EgoPED |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, d in rows.items():
        g, e = d["published_GTG2Vid_EgoPED_ED_F1"]
        for key, nm in names:
            x = d["runs"][key]
            ci = x["ED_F1@0.5_ci95"]
            L.append(f"| {t} | {nm} | {pct(x['ED_F1@0.5_normal'])} | {pct(x['ED_F1@0.5_error'])} | "
                     f"{pct(x['ED_F1@0.5_mean'])} [{pct(ci[0])}, {pct(ci[1])}] | {pct(x['EDA_balanced'])} | "
                     f"{pct(x['micro_AUC'])} | {g if key == 'error_text' else ''} | {e if key == 'error_text' else ''} |")
    L += ["", "GTG2Vid and EgoPED columns: published ED F1@.5 mean (GTG2Vid ICCV 2025, Table 3). They are offline "
          "(whole video) methods; ours sees only current and past frames.", ""]
    L += ["## Live alerts", "", "| task | run | precision | recall | F1 [95% CI] | false alerts / 10 min | "
          "anomaly alerts / 10 min on normal CV |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for t, d in rows.items():
        for key, nm in names:
            x = d["runs"][key]
            cvr = {"error_text": d["cv_replay_normal"]["error_text"],
                   "baseline_classifier_cal": d["cv_replay_normal"]["baseline_cal"]}.get(key)
            cv = f"{cvr['anomaly_alerts_per_10min']:.1f}" if cvr else ""
            ci = x["alert_f1_ci95"]
            L.append(f"| {t} | {nm} | {x['alert_precision']:.2f} | {x['alert_recall']:.2f} | {x['alert_f1']:.2f} "
                     f"[{ci[0]:.2f}, {ci[1]:.2f}] | {x['false_alerts_per_10min']:.1f} | {cv} |")
    L += ["", "## Per error type: share of error segments flagged / alert recall", "",
          "| task | run | Modification | Slip | Correction | Addition | Omission |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for t, d in rows.items():
        for key, nm in names[:3]:
            pt = d["runs"][key]["per_type"]
            cells = []
            for ty in ("Modification", "Slip", "Correction", "Addition", "Omission"):
                s = pt["segment_detection"].get(ty)
                a = pt["alert_recall"].get(ty)
                cells.append((f"{pct(s['rate'])}" if s else "-") + " / " +
                             (f"{pct(a['rate'])} (n={a['total']})" if a else "-"))
            L.append(f"| {t} | {nm} | " + " | ".join(cells) + " |")
    L += ["", "## Error type recognition (GTG2Vid's ER metrics)", "",
          "EAcc = share of error types with F1@0 > 0; w-F1@0 = EAcc x mean F1@0 over the error types present "
          "(definitions from the paper's text). End to end: the type is the causal 3 s majority of per frame "
          "argmax types, on frames our system flags (graph or anomaly). Naive = every flagged frame called a "
          "modification (the paper's naive predictor, on our flags). Given GT segments: majority type inside each "
          "ground truth error segment, i.e. recognition with perfect detection.", "",
          "Majority = the share of the most common ground truth error type, the accuracy of always guessing it.", "",
          "| task | run | EAcc | w-F1@0 | naive w-F1@0 | type acc. given GT segments | majority | GTG2Vid w-F1@0 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, d in rows.items():
        for key, nm in names[:2]:
            er = d["runs"][key]["error_recognition"]
            pub = d.get("published_GTG2Vid_wF1@0")
            gts = er["given_gt_error_segments"]
            maj = max(v["total"] for v in gts["per_type"].values()) / gts["n_segments"]
            top = max(gts["per_type"], key=lambda k: gts["per_type"][k]["total"])
            L.append(f"| {t} | {nm} | {pct(er['end_to_end']['EAcc'])} | {pct(er['end_to_end']['w-F1@0'])} | "
                     f"{pct(er['naive_modification_on_same_flags']['w-F1@0'])} | "
                     f"{pct(er['given_gt_error_segments']['accuracy'])} (n={er['given_gt_error_segments']['n_segments']}) | "
                     f"{pct(maj)} ({top}) | "
                     f"{pub if (pub is not None and key == 'error_text') else ''} |")
    L += ["", "## Variant choice (normal-only proxy) and ablation", "",
          "Proxy: AUC of a held out normal frame scored under a random wrong step vs its own step. The test "
          "numbers of the other variants are an ablation reported after the fact; they were not used to choose.", "",
          "| task | chosen | " + " | ".join(VARIANTS) + " |", "| --- | --- | " + " | ".join("---" for _ in VARIANTS) + " |"]
    for t, d in rows.items():
        L.append(f"| {t} proxy AUC | {d['variant']} | " + " | ".join(f"{d['proxy_auc'][v]:.3f}" for v in VARIANTS) + " |")
        ab = d.get("ablation_variants_test_not_used_for_selection", {})
        cells = []
        for v in VARIANTS:
            x = d["runs"]["error_text"] if v == d["variant"] else ab.get(v)
            cells.append(f"{pct(x['ED_F1@0.5_mean'])} / {x['false_alerts_per_10min']:.1f}" if x else "")
        L.append(f"| {t} test ED F1 mean / FA per 10 min | | " + " | ".join(cells) + " |")
    findings = REPO / "results" / "error_text_findings.md"  # hand written reading of this run, kept on regenerate
    if findings.exists():
        L += ["", findings.read_text(encoding="utf-8").strip()]
    (REPO / "results" / "error_text_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote results/error_text_summary.md ({len(rows)} tasks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="tea", help="an EgoPER task or 'all'")
    ap.add_argument("--gtg-root", default=str(REPO.parent / "G2G2Vid" / "Dataset" / "EgoPER"))
    ap.add_argument("--annotation", default=str(REPO / "data" / "EgoPER" / "annotation.json"))
    ap.add_argument("--variant", choices=VARIANTS, default=None, help="skip the proxy choice")
    ap.add_argument("--fa-budget", type=float, default=2.0, help="anomaly alerts per 10 min on normal CV")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--summary", action="store_true", help="also write results/error_text_summary.md")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    tasks = TASKS if args.task == "all" else [args.task]
    if not args.summary_only:
        for t in tasks:
            task_main(args, t)
    if args.summary or args.summary_only:
        summary(TASKS)


if __name__ == "__main__":
    main()
