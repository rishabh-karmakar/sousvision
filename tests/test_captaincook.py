"""CaptainCook4D loader, task graphs and per category recall, on synthetic files only."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from sousvision.captaincook import CAPTAINCOOK_TASKS, TASK_GRAPHS, CaptainCook4D, tagged_intervals
from sousvision.captaincook.task_graphs import pretty_step, step_edges, step_ids
from sousvision.egoper.evaluate import EvalConfig, error_intervals, run_video, summarize
from sousvision.classifier import ClassifierScorer

TASK = "breakfastburritos"
NAMES = TASK_GRAPHS[TASK]["steps"]
# a valid order for the official burrito graph
ORDER = [6, 1, 2, 3, 9, 11, 5, 10, 8, 4, 7]


def _write(root: Path, videos: dict[str, list[str]], official: list[dict] | None,
           train=("v1",), test=("v2",)) -> tuple[Path, Path | None]:
    a2i = {"BG": 0, **{name: sid for sid, name in NAMES.items()}}
    (root / "action2idx.json").write_text(json.dumps({TASK: a2i}))
    lab = root / TASK / f"{TASK}_labels_10fps" / "labels_10fps"
    lab.mkdir(parents=True)
    for vid, lines in videos.items():
        (lab / f"{vid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / TASK / "training.txt").write_text("\n".join(train) + "\n")
    (root / TASK / "test.txt").write_text("\n".join(test) + "\n")
    off = None
    if official is not None:
        off = root / "official"
        off.mkdir()
        (off / "error_annotations.json").write_text(json.dumps(official))
    return root, off


def _lines(spec: list[tuple[int, int, str]]) -> list[str]:
    """[(action id, n frames at 10 fps, error category or '')] -> label lines."""
    out = []
    for sid, n, err in spec:
        name = "BG" if sid == 0 else NAMES[sid]
        out += [f"{name}|{err}|desc" if err else f"{name}|Normal"] * n
    return out


def test_official_graphs_are_dags_over_all_steps():
    for task in CAPTAINCOOK_TASKS:
        ids = step_ids(task)
        assert ids == list(range(1, TASK_GRAPHS[task]["last"]))
        # every real step is reachable from START and reaches END in the full graph
        edges = TASK_GRAPHS[task]["edges"]
        assert {b for a, b in edges} | {a for a, b in edges} == set(range(TASK_GRAPHS[task]["last"] + 1))
        assert all(a != 0 and b != TASK_GRAPHS[task]["last"] for a, b in step_edges(task))
    assert pretty_step("Whisk-Whisk the egg") == "Whisk the egg"


def test_labels_to_segments_and_1fps_rows(tmp_path):
    v1 = _lines([(0, 5, "")] + [(s, 20, "") for s in ORDER] + [(0, 7, "")])
    root, _ = _write(tmp_path, {"v1": v1, "v2": v1}, None)
    ds = CaptainCook4D(root, TASK)
    g = ds.task_graph()
    g.validate()
    assert g.is_valid_order(ORDER)
    ann = ds.annotations["v1"]
    assert ann.duration == pytest.approx(len(v1) / 10)
    acts10 = ann.actions10
    acts1 = ann.frame_actions(1.0)
    assert len(acts1) == ann.n_frames(1.0) == int(np.ceil(len(v1) / 10))
    assert np.array_equal(acts1, acts10[np.round(np.arange(len(acts1)) * 10).astype(int)])
    assert [s.action for s in ann.segments if s.action] == ORDER
    assert ds.split("training") == ["v1"] and ds.split("validation") == []
    assert ds.gt_omitted("v1") == set()  # no official file: absent steps


def test_close_names_resolve(tmp_path):
    v1 = _lines([(6, 10, "")])
    v1[3] = v1[3].replace("microwave-safe", "microwave safe")  # spelling drift
    root, _ = _write(tmp_path, {"v1": v1, "v2": v1}, None)
    assert set(CaptainCook4D(root, TASK).annotations["v1"].actions10.tolist()) == {6}


def _official_v2():
    steps = []
    t = 0.0
    for sid in ORDER:
        rec = {"description": NAMES[sid], "step_id": 100 + sid, "start_time": t, "end_time": t + 2.0}
        if sid == 5:
            rec.update(start_time=-1.0, end_time=-1.0, errors=[{"tag": "Missing Step"}])
        else:
            t += 2.0
        if sid == 9:
            rec["errors"] = [{"tag": "Order Error"}]
        if sid == 3:
            rec["errors"] = [{"tag": "Measurement Error"}, {"tag": "Order Error"}]
        steps.append(rec)
    return [{"recording_id": "v2", "activity_id": 7, "is_error": True, "step_annotations": steps},
            {"recording_id": "v1", "activity_id": 7, "is_error": False, "step_annotations": [
                {"description": NAMES[s], "step_id": s, "start_time": 2.0 * i,
                 "end_time": 2.0 * i + 2} for i, s in enumerate(ORDER)]}]


def _v2_lines():
    # GTG2Vid style: first step (starts at t=0) lost to BG, Missing Step absent,
    # Order-only step 9 labelled Normal, step 3 keeps only its first category
    spec = []
    for sid in [s for s in ORDER if s != 5]:
        err = "Measurement Error" if sid == 3 else ""
        spec.append((0 if sid == 6 else sid, 20, err))
    return _lines(spec)


def test_official_tags_order_and_missing(tmp_path):
    root, off = _write(tmp_path, {"v1": _lines([(s, 20, "") for s in ORDER]), "v2": _v2_lines()},
                       _official_v2())
    ds = CaptainCook4D(root, TASK, off)
    g = ds.task_graph()
    ann = ds.annotations["v2"]
    assert ds.gt_omitted("v2") == {5}
    by_act = {s.action: s for s in ann.segments if s.action}
    assert by_act[9].tags == ("Order Error",) and by_act[9].is_error
    assert set(by_act[3].tags) == {"Measurement Error", "Order Error"}
    # frame errors stay GTG2Vid's: the Order-only step is normal at frame level
    lo, hi = int(by_act[9].start), int(by_act[9].end)
    assert not ann.frame_errors(1.0)[lo:hi].any()
    assert ann.frame_errors(1.0)[int(by_act[3].start):int(by_act[3].end)].all()
    assert 6 not in by_act  # GTG2Vid lost the t = 0 step

    ivs = tagged_intervals(ann, g, ds.gt_omitted("v2"))
    assert [(a, b) for a, b, _ in ivs] == error_intervals(ann, g, {5})
    tags = [t for _, _, ts in ivs for t in ts]
    assert tags.count("Order Error") == 2 and tags.count("Missing Step") == 1
    # Missing "Mix" (5) becomes visible at its first dependent step that happened: Pour (8)
    miss = next((a, b) for a, b, ts in ivs if "Missing Step" in ts)
    assert miss == (by_act[8].start, by_act[8].end)
    assert ds.error_tags("v2") == {"Missing Step": 1, "Order Error": 2, "Measurement Error": 1}

    off_ds = CaptainCook4D(root, TASK, off, labels="official")
    oa = off_ds.annotations["v2"]
    assert oa.segments[0].action == 6 and oa.segments[0].start == 0.0  # t = 0 step kept
    s9 = next(s for s in oa.segments if s.action == 9)
    assert oa.frame_errors(1.0)[int(s9.start):int(s9.end)].all()  # Order is a frame error here


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_captaincook_eval.py"
    spec = importlib.util.spec_from_file_location("run_captaincook_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pipeline_and_category_recall_end_to_end(tmp_path):
    """Scripted recogniser replays v2's labels through the real pipeline and the
    per category recall; the order swap and the missing step must be caught."""
    # v2 performed out of graph order: salsa (9) before microwave (2)
    order = [6, 1, 9, 2, 3, 11, 10, 8, 4, 7]  # 5 (Mix) missing
    spec = [(s, 40, "") for s in order]
    root, off = _write(tmp_path, {"v1": _lines([(s, 20, "") for s in ORDER]), "v2": _lines(spec)},
                       [{"recording_id": "v2", "activity_id": 7, "is_error": True, "step_annotations": [
                           {"description": NAMES[s], "step_id": s, "start_time": 4.0 * i,
                            "end_time": 4.0 * i + 4,
                            **({"errors": [{"tag": "Order Error"}]} if s in (9, 2) else {})}
                           for i, s in enumerate(order)]
                           + [{"description": NAMES[5], "step_id": 5, "start_time": -1,
                               "end_time": -1, "errors": [{"tag": "Missing Step"}]}]}])
    ds = CaptainCook4D(root, TASK, off)
    g = ds.task_graph()
    ann = ds.annotations["v2"]
    labels = [0] + g.ids
    eye = np.eye(len(labels), dtype=np.float32)

    def onehot(acts):  # a perfect "encoder": the step id as a one hot vector
        return eye[[labels.index(int(a)) for a in acts]]

    tr = ds.annotations["v1"].frame_actions(1.0)
    scorer = ClassifierScorer.fit(labels, [onehot(tr)], [tr], window=1, C=10.0,
                                  with_anomaly=False)
    embs = onehot(ann.frame_actions(1.0))
    cfg = EvalConfig()
    pv = [run_video(g, scorer, embs, ann, cfg, None, None, ds.gt_omitted("v2"))]
    res = summarize(pv, ds, g, cfg)
    assert res["n_videos"] == 1 and 0 <= res["egoper"]["ED_F1@0.5"] <= 1
    mod = _load_script()
    pc = mod.category_recall(ds, g, pv, cfg.alert_tolerance_s)
    assert pc["intervals"]["Order Error"]["total"] == 2
    assert pc["intervals"]["Order Error"]["hit"] >= 1
    assert pc["instances"]["Missing Step"]["total"] == 1
    assert pc["missing_step_end_of_video"]["never_started"] == 1
    ref = mod.reference_ed(pv)
    assert ref["all_normal"]["error"] == 0.0


def test_match_with_types_greedy():
    mod = _load_script()
    ev = [{"t": 5.0, "type": "out_of_order"}, {"t": 6.0, "type": "step_started"},
          {"t": 30.0, "type": "skipped"}]
    assert mod.match_with_types(ev, [(0, 10), (2, 8), (25, 26)], 10.0) == ["out_of_order", None, "skipped"]
