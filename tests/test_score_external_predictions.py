"""score_external_predictions.py on small synthetic GTG2Vid style output files."""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("sep", SCRIPTS / "score_external_predictions.py")
sep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sep)

ACTIONS = {"BG": 0, "boil": 1, "pour": 2, "steep": 3}
TYPES = {"Normal": 0, "Error_Modification": 1, "Error_Slip": 2, "Error_Correction": 3,
         "Error_Addition": 4}

# (action, type, seconds) per segment, 10 fps
VIDEOS = {
    "v1": [("BG", "Normal", 2), ("boil", "Normal", 5), ("pour", "Error_Slip", 4),
           ("steep", "Normal", 6), ("BG", "Normal", 3)],
    "v2": [("BG", "Normal", 1), ("boil", "Normal", 4), ("dance", "Error_Addition", 3),
           ("steep", "Normal", 5)],  # pour omitted, an unknown action becomes an addition
}


def _frames(segs):
    out = []
    for a, t, sec in segs:
        out += [(a, t)] * int(sec * 10)
    return out


def _write(tmp: Path, ed_override=None):
    meta, labels, pred = tmp / "meta", tmp / "labels", tmp / "output"
    for d in (meta, labels, *(pred / k for k in ("tas", "tas_nodrop", "ed", "er"))):
        d.mkdir(parents=True, exist_ok=True)
    (meta / "action2idx.json").write_text(json.dumps({"tea": ACTIONS}))
    (meta / "actiontype2idx.json").write_text(json.dumps(TYPES))
    for vid, segs in VIDEOS.items():
        fr = _frames(segs)
        (labels / f"{vid}.txt").write_text("\n".join(f"{a}|{t}" for a, t in fr) + "\n")
        ed = [int(t != "Normal") for _, t in fr]  # perfect error detection
        tas = [-1 if t != "Normal" else ACTIONS.get(a, -1) for a, t in fr]
        if ed_override and vid in ed_override:
            ed = ed_override[vid]
        for k, v in (("ed", ed), ("tas", tas), ("tas_nodrop", tas), ("er", ed)):
            (pred / k / f"{vid}.txt").write_text(json.dumps(v))
    return meta, labels, pred


def _args(meta, labels, pred, tmp, **kw):
    base = dict(task="tea", pred_dir=str(pred), label_dir=str(labels), meta_dir=str(meta),
                action_key=None, egoper_root=None, split_file=None, their_log_dir=None,
                fps=1.0, name="GTG2Vid (our run, offline)", out=str(tmp / "r.json"))
    base.update(kw)
    return Namespace(**base)


def test_label_file_parsing(tmp_path):
    meta, labels, _ = _write(tmp_path)
    acts, types = sep.read_label_file(labels / "v2.txt", ACTIONS, TYPES)
    assert len(acts) == 130
    assert set(acts[50:80]) == {-1} and set(types[50:80]) == {4}  # unknown action -> addition
    assert set(acts[:10]) == {0} and set(types[:10]) == {0}


def test_perfect_predictions_score_perfectly(tmp_path):
    meta, labels, pred = _write(tmp_path)
    res = sep.run(_args(meta, labels, pred, tmp_path))
    nat = res["cross_check"]["native_10fps_label_files"]
    assert nat["ED_F1@0.5"] == {"normal": 1.0, "error": 1.0, "mean": 1.0}
    assert nat["EDA@0.5"] == 1.0
    assert res["egoper"]["ED_F1@0.5"] == 1.0
    assert res["egoper"]["EDA_balanced"] == 1.0
    # one alert per error segment, at its start: v1 at 7.0 s, v2 at 5.0 s
    assert res["live"]["alert_precision"] == 1.0 and res["live"]["alert_recall"] == 1.0
    assert res["live"]["false_alerts_per_10min"] == 0.0
    assert res["system"]["kind"] == "baseline" and res["system"]["offline"]
    assert res["n_videos"] == 2


def test_errors_counted_like_segmental_f1(tmp_path):
    # v1: error flagged over 2 s of the 4 s slip (IoU 0.5 -> still a hit) plus a
    # 1 s false segment at 15 s; v2 left perfect.
    fr = _frames(VIDEOS["v1"])
    ed = [0] * len(fr)
    ed[70:90] = [1] * 20
    ed[150:160] = [1] * 10
    meta, labels, pred = _write(tmp_path, {"v1": ed})
    res = sep.run(_args(meta, labels, pred, tmp_path))
    c = res["cross_check"]["native_10fps_label_files"]["ED_counts"]
    # error: v1 hit (IoU 20/40 = 0.5) + false segment, v2 hit
    assert c["error"] == {"tp": 2, "fp": 1, "fn": 0}
    # normal, v1: gt runs [0,70) [110,200); pred runs [0,70) [90,150) [160,200)
    # -> [0,70) hit; [90,150) IoU 40/110 miss; [160,200) IoU 40/90 miss; gt [110,200) unmatched
    assert c["normal"]["tp"] == 1 + 2 and c["normal"]["fp"] == 2 and c["normal"]["fn"] == 1
    assert res["live"]["alert_precision"] == 2 / 3


def test_subsample_and_segment_starts():
    x = np.arange(25)
    assert sep.subsample(x, 10, 1).tolist() == [0, 10, 20]
    assert sep.segment_starts(np.array([0, 1, 1, 0, 1]), 10) == [0.1, 0.4]


def test_parse_their_log(tmp_path):
    log = tmp_path / "error_detection.txt"
    log.write_text(
        "|       Action       |Precision@0.500| Recall@0.500  | F1@0.500 |\n"
        "|       Error        |     37.2      |     36.8      |   37.0   |\n"
        "|       Normal       |     55.9      |     47.7      |   51.5   |\n\n\n"
        "Avg F1@0.500: 44.2\n\n\n\nOmission Detecion:\n|oIoU:42.7|oAcc:87.2|")
    r = sep.parse_their_ed_log(log)
    assert r["0.500"]["error"]["f1"] == 37.0 and r["0.500"]["normal"]["f1"] == 51.5
    assert r["0.500"]["mean"] == 44.2
    assert r["omission"] == {"IoU": 42.7, "acc": 87.2}
