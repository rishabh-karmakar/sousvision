"""Score another system's frame predictions with SousVision's metrics.

Built for GTG2Vid (Lee & Elhamifar, ICCV 2025). Its eval with `--vis` writes one
JSON list per test video under `<output>/{tas,tas_nodrop,ed,er}/<video>.txt`, at
10 fps: `tas` step ids (-1 = error / addition frame), `ed` 0/1 error flags, `er`
error type ids. This script reads those files (it does not import or copy any
GTG2Vid code) and reports:

* the SousVision table metrics at 1 fps (predictions subsampled: second j takes
  the 10 fps frame 10 j), through `evaluate.summarize`, so the JSON has the same
  shape as the other `results/*.json` files and `make_results_table.py` lists it;
* a cross check block: error F1@0.5 and EDA at the native 10 fps on the label
  files GTG2Vid itself evaluates against, next to the numbers its own logs report
  (parsed from `log/error_detection.txt` when `--their-log-dir` is given).

Alerts: GTG2Vid has none. We treat the start of each predicted error segment
(10 fps) as an alert. GTG2Vid aligns the whole video to the task graph before it
decides anything, so every number here is OFFLINE, not comparable as a live
system.

    python scripts/score_external_predictions.py --task tea \
        --pred-dir ../external/GTG2Vid/ckpts/EgoPER/tea/best/output \
        --label-dir ../external/GTG2Vid/data/EgoPER/tea/refined_label_v3 \
        --meta-dir ../external/GTG2Vid/data/EgoPER \
        --egoper-root data/EgoPER \
        --their-log-dir ../external/GTG2Vid/ckpts/EgoPER/tea/best/log \
        --out results/gtg2vid_tea.json

Without `--egoper-root` (CaptainCook4D), ground truth comes from the label files,
the step graph has no edges and omission metrics are n/a.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper import metrics as M  # noqa: E402
from sousvision.egoper.data import EgoPER, Segment, VideoAnnotation  # noqa: E402
from sousvision.egoper.evaluate import EvalConfig, error_intervals, summarize  # noqa: E402
from sousvision.graph import Step, StepGraph  # noqa: E402

NATIVE_FPS = 10.0
ED_IOUS = (0.0, 0.01, 0.1, 0.25, 0.5)  # the overlaps GTG2Vid's logs report
ADDITION_NAMES = ("Error_Addition", "Other")  # EgoPER, CaptainCook4D


# ---------------------------------------------------------------- reading files
def read_pred(path: Path) -> np.ndarray:
    return np.asarray(json.loads(path.read_text()), dtype=np.int64)


def read_label_file(path: Path, action2idx: dict[str, int], type2idx: dict[str, int],
                    addition_names=ADDITION_NAMES) -> tuple[np.ndarray, np.ndarray]:
    """Per frame (action id, type id) from `action|type[|description]` lines.

    Additions (and actions missing from action2idx) get action -1, as in the
    GTG2Vid loader's convention; their type stays an error type.
    """
    acts, types = [], []
    add_type = next((type2idx[n] for n in addition_names if n in type2idx), None)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        tok = line.split("|")
        action, atype = tok[0], tok[1].strip()
        if atype in addition_names:
            a = -1
        elif action in action2idx:
            a = action2idx[action]
        else:
            a, atype = -1, None
        t = type2idx[atype] if atype is not None else add_type
        acts.append(a)
        types.append(int(t if t is not None else 1))
    return np.asarray(acts, dtype=np.int64), np.asarray(types, dtype=np.int64)


def annotation_from_frames(video_id: str, actions: np.ndarray, types: np.ndarray,
                           fps: float = NATIVE_FPS) -> VideoAnnotation:
    """Runs of constant (action, type) as segments in seconds."""
    segs = []
    n = len(actions)
    start = 0
    for i in range(1, n + 1):
        if i == n or actions[i] != actions[start] or types[i] != types[start]:
            segs.append(Segment(start / fps, i / fps, int(actions[start]), int(types[start])))
            start = i
    return VideoAnnotation(video_id, segs)


class LabelDataset:
    """The parts of `EgoPER` that `summarize` uses, backed by frame label files."""

    def __init__(self, task: str, annotations: dict[str, VideoAnnotation],
                 actiontype2idx: dict[str, int], step_ids: list[int]):
        self.task = task
        self.annotations = annotations
        self.actiontype2idx = actiontype2idx
        self._steps = set(step_ids)

    def gt_omitted(self, video_id: str) -> set[int]:
        return self._steps - self.annotations[video_id].observed_steps()


# ---------------------------------------------------------------- conversion
def subsample(x: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Point sample: output frame j is the input frame at time j / dst_fps."""
    if src_fps == dst_fps:
        return np.asarray(x)
    n = int(np.ceil(len(x) * dst_fps / src_fps))
    idx = np.minimum((np.arange(n) * src_fps / dst_fps).round().astype(int), len(x) - 1)
    return np.asarray(x)[idx]


def segment_starts(flags: np.ndarray, fps: float) -> list[float]:
    """Times (s) where a run of flagged frames begins."""
    f = np.asarray(flags).astype(bool)
    starts = np.flatnonzero(f & ~np.r_[False, f[:-1]])
    return [float(s / fps) for s in starts]


def per_video_record(video_id: str, preds: dict[str, np.ndarray], ann: VideoAnnotation,
                     ds, graph: StepGraph, fps: float, native_fps: float = NATIVE_FPS) -> dict:
    """The dict `evaluate.run_video` would return, built from saved predictions."""
    ed = subsample(preds["ed"] > 0, native_fps, fps)
    tas = subsample(preds["tas"], native_fps, fps)
    gt_actions = ann.frame_actions(fps)
    gt_errors = ann.frame_errors(fps)
    m = min(len(ed), len(gt_actions))
    step_set = set(graph.ids)
    fg = gt_actions[:m] > 0
    return {
        "video_id": video_id,
        "n_frames": m,
        "gt_actions": gt_actions[:m],
        "gt_errors": gt_errors[:m],
        "score": ed[:m].astype(float),
        "pred_labels": tas[:m],
        # steps GTG2Vid's alignment kept (it sets error frames to background first)
        "pred_steps": {int(s) for s in np.unique(preds["tas"]) if int(s) in step_set},
        # offline: start of each predicted error segment, at the native rate
        "alerts": [t for t in segment_starts(preds["ed"] > 0, native_fps) if t < m / fps],
        "error_intervals": error_intervals(ann, graph, ds.gt_omitted(video_id)),
        "step_acc": float((tas[:m][fg] == gt_actions[:m][fg]).mean()) if fg.any() else float("nan"),
        "gate": {"escalation_rate": float("nan")},
        "decide_ms": [float("nan")],
        "events": [],
    }


# ---------------------------------------------------------------- cross check
def native_scores(gt: dict[str, tuple[np.ndarray, np.ndarray]],
                  preds: dict[str, dict[str, np.ndarray]]) -> dict:
    """Error F1@0.5 and EDA at 10 fps against the label files, all frames kept."""
    counts, split, vids = [], [], []
    for vid, (acts, types) in gt.items():
        if vid not in preds:
            continue
        ge = types > 0
        pe = preds[vid]["ed"][: len(ge)] > 0
        if len(pe) != len(ge):
            raise ValueError(f"{vid}: {len(pe)} predicted frames vs {len(ge)} labelled")
        counts.append(M.ed_segment_counts(ge, pe))
        split.append(M.eda_split_counts(acts, ge, pe))
        vids.append(vid)
    c = np.stack(counts).sum(0)
    s = np.stack(split).sum(0)
    f1 = M.ed_f1_from_counts(c)
    by_iou = {}
    for thr in ED_IOUS:
        ct = sum(M.ed_segment_counts(gt[v][1] > 0, preds[v]["ed"][: len(gt[v][1])] > 0, thr)
                 for v in vids)
        by_iou[f"{thr:.3f}"] = M.ed_f1_from_counts(ct)
    return {
        "n_videos": len(vids),
        "ED_F1@0.5": f1,
        "ED_F1_by_IoU": by_iou,
        "ED_counts": {"normal": dict(zip(("tp", "fp", "fn"), c[0].tolist())),
                      "error": dict(zip(("tp", "fp", "fn"), c[1].tolist()))},
        "EDA@0.5": float(M.eda_from_counts(s)),
        "EDA_balanced@0.5": float(M.balanced_eda_from_counts(s)),
    }


def parse_their_ed_log(path: Path) -> dict:
    """F1, precision and recall at each IoU from GTG2Vid's error_detection.txt,
    plus the omission line (EgoPER only)."""
    out: dict = {}
    thr = None
    for line in path.read_text().splitlines():
        m = re.search(r"F1@(\d\.\d+)\s*\|", line)
        if m:
            thr = m.group(1)
            out.setdefault(thr, {})
            continue
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if thr and len(cells) == 4 and cells[0] in ("Error", "Normal"):
            out[thr][cells[0].lower()] = {"precision": float(cells[1]), "recall": float(cells[2]),
                                          "f1": float(cells[3])}
        m = re.search(r"Avg F1@(\d\.\d+):\s*([\d.]+)", line)
        if m:
            out.setdefault(m.group(1), {})["mean"] = float(m.group(2))
        m = re.search(r"oIoU:([\d.]+)\|oAcc:([\d.]+)", line)
        if m:
            out["omission"] = {"IoU": float(m.group(1)), "acc": float(m.group(2))}
    return out


def log_gaps(cross: dict) -> dict:
    """Largest |our F1 - their F1| in points over both classes, for IoU > 0 and
    IoU = 0 apart. Their matcher shares one hit list across classes, which only
    changes anything at IoU 0, where a zero overlap still counts as a match."""
    ours, theirs = cross["native_10fps_label_files"]["ED_F1_by_IoU"], cross["their_log"]
    out = {}
    for name, keep in (("iou>0", lambda k: float(k) > 0), ("iou=0", lambda k: float(k) == 0)):
        d = [abs(ours[k][c] * 100 - theirs[k][c]["f1"]) for k in ours if keep(k) and k in theirs
             for c in ("normal", "error") if c in theirs[k]]
        out[name] = max(d) if d else float("nan")
    return out


def their_style_omission(per_video: list[dict], ds, steps: set[int]) -> dict:
    """Omission IoU / acc pooled over videos with at least one omitted step, the
    way GTG2Vid reports it (ours averages per video over all videos)."""
    inter = union = total = 0
    n = 0
    for v in per_video:
        gt = ds.gt_omitted(v["video_id"])
        if not gt:
            continue
        pred = steps - v["pred_steps"]
        inter += len(pred & gt)
        union += len(pred | gt)
        total += len(gt)
        n += 1
    return {"n_videos": n, "IoU": inter / union if union else float("nan"),
            "acc": inter / total if total else float("nan")}


# ---------------------------------------------------------------- main
def run(args) -> dict:
    pred_dir, label_dir, meta = Path(args.pred_dir), Path(args.label_dir), Path(args.meta_dir)
    key = args.action_key or args.task
    action2idx = {k: int(v) for k, v in json.loads((meta / "action2idx.json").read_text())[key].items()}
    type2idx = {k: int(v) for k, v in json.loads((meta / "actiontype2idx.json").read_text()).items()}

    vids = sorted(p.stem for p in (pred_dir / "ed").glob("*.txt"))
    if args.split_file:
        keep = {ln.strip() for ln in Path(args.split_file).read_text().splitlines() if ln.strip()}
        vids = [v for v in vids if v in keep]
    if not vids:
        raise SystemExit(f"no predictions under {pred_dir / 'ed'}")
    preds = {v: {k: read_pred(pred_dir / k / f"{v}.txt")
                 for k in ("tas", "tas_nodrop", "ed", "er") if (pred_dir / k / f"{v}.txt").exists()}
             for v in vids}
    label_gt = {v: read_label_file(label_dir / f"{v}.txt", action2idx, type2idx) for v in vids}

    if args.egoper_root:
        ds = EgoPER(args.egoper_root, args.task)
        graph = ds.task_graph()
        missing = [v for v in vids if v not in ds.annotations]
        if missing:
            raise SystemExit(f"{len(missing)} videos not in annotation.json, e.g. {missing[0]}")
        gt_source = "annotation.json (SousVision loader)"
    else:
        step_ids = sorted(i for n, i in action2idx.items() if n != "BG" and i > 0)
        graph = StepGraph(name=args.task, steps=[Step(id=i, name=str(i)) for i in step_ids], edges=[])
        ds = LabelDataset(args.task, {v: annotation_from_frames(v, *label_gt[v]) for v in vids},
                          type2idx, step_ids)
        gt_source = "GTG2Vid label files"

    cfg = EvalConfig(fps=args.fps)
    per_video = [per_video_record(v, preds[v], ds.annotations[v], ds, graph, args.fps) for v in vids]
    res = summarize(per_video, ds, graph, cfg)
    for k in ("escalation_rate", "decide_ms_p50", "decide_ms_p95"):
        res["live"][k] = float("nan")
    if not args.egoper_root:  # no task graph edges: omission is not defined here
        res["egoper"]["omission_IoU"] = res["egoper"]["omission_acc"] = float("nan")

    # cross check: same predictions, three ground truth / rate settings
    label_ds = LabelDataset(args.task, {v: annotation_from_frames(v, *label_gt[v]) for v in vids},
                            type2idx, list(graph.ids))
    pv_label_1fps = [per_video_record(v, preds[v], label_ds.annotations[v], label_ds, graph, args.fps)
                     for v in vids]
    lab1 = np.stack([M.ed_segment_counts(p["gt_errors"], p["score"] >= 0.5) for p in pv_label_1fps]).sum(0)
    cross = {
        "native_10fps_label_files": native_scores(label_gt, preds),
        "label_files_1fps": {"ED_F1@0.5": M.ed_f1_from_counts(lab1)},
        "main_1fps": {"gt": gt_source,
                      "ED_F1@0.5": {"normal": res["egoper"]["ED_F1@0.5_normal"],
                                    "error": res["egoper"]["ED_F1@0.5_error"],
                                    "mean": res["egoper"]["ED_F1@0.5"]}},
    }
    if args.egoper_root:
        cross["omission_their_style"] = their_style_omission(per_video, ds, set(graph.ids))
    if args.their_log_dir:
        log = Path(args.their_log_dir) / "error_detection.txt"
        if log.exists():
            cross["their_log"] = parse_their_ed_log(log)
            cross["max_abs_diff_vs_their_log"] = log_gaps(cross)

    res["system"] = {
        # "baseline" kind makes make_results_table.py list the row as is
        "kind": "baseline",
        "name": args.name,
        "offline": True,
        "source": str(pred_dir),
        "note": ("GTG2Vid aligns the whole video to a task graph, so it is offline; alerts are "
                 "the starts of its predicted error segments. Predictions are 10 fps, "
                 f"subsampled to {args.fps:g} fps for the main metrics. micro AUC comes from "
                 "binary error flags, so its ROC has one operating point."),
    }
    res["cross_check"] = cross
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--pred-dir", required=True, help="GTG2Vid output dir with tas/ ed/ er/")
    ap.add_argument("--label-dir", required=True, help="10 fps label files (action|type per line)")
    ap.add_argument("--meta-dir", required=True, help="dir with action2idx.json, actiontype2idx.json")
    ap.add_argument("--action-key", default=None, help="key in action2idx.json (default: task)")
    ap.add_argument("--egoper-root", default=None, help="SousVision EgoPER root for ground truth")
    ap.add_argument("--split-file", default=None, help="only score videos listed here")
    ap.add_argument("--their-log-dir", default=None, help="GTG2Vid log/ dir to compare against")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--name", default="GTG2Vid (our run, offline)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
    cc = res["cross_check"]
    nat = cc["native_10fps_label_files"]["ED_F1@0.5"]
    print(f"{args.task}: {res['n_videos']} videos")
    print(f"  ours @10fps on their labels  ED F1@0.5 N {nat['normal']*100:.1f} / E {nat['error']*100:.1f}"
          f" / mean {nat['mean']*100:.1f}")
    if "their_log" in cc and "0.500" in cc["their_log"]:
        t = cc["their_log"]["0.500"]
        print(f"  their log                    ED F1@0.5 N {t['normal']['f1']:.1f} / "
              f"E {t['error']['f1']:.1f} / mean {t.get('mean', float('nan')):.1f}")
        gap = cc["max_abs_diff_vs_their_log"]
        print(f"  max |ours - theirs| (F1 pts, both classes): IoU 0.01-0.5 {gap['iou>0']:.2f}, "
              f"IoU 0 {gap['iou=0']:.2f}")
    e = res["egoper"]
    print(f"  ours @{args.fps:g}fps ({cc['main_1fps']['gt']}): ED F1 mean {e['ED_F1@0.5']*100:.1f}, "
          f"EDA sweep {e['EDA_sweep']*100:.1f}, balanced {e['EDA_balanced_sweep']*100:.1f}, "
          f"AUC {e['micro_AUC']*100:.1f}, alert F1 {res['live']['alert_f1']:.2f}, "
          f"FA/10min {res['live']['false_alerts_per_10min']:.1f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
