"""OracleScorer, oracle eval, trivial baselines and the results table. No GPU, network or data."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from helpers import chain_graph
from sousvision.egoper.data import EgoPER, Segment, VideoAnnotation
from sousvision.egoper.evaluate import EvalConfig, run_video
from sousvision.egoper.synthetic import make_dataset
from sousvision.scorer import OracleScorer

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


oracle = load_script("run_oracle_eval")
baselines = load_script("run_baselines")
table = load_script("make_results_table")


def tiny_video() -> VideoAnnotation:
    # steps 1, 2, then 4 (3 skipped), with an addition (-1) and background
    return VideoAnnotation("v0", [
        Segment(0, 3, 0, 0), Segment(3, 8, 1, 0), Segment(8, 13, 2, 0),
        Segment(13, 15, -1, 4), Segment(15, 20, 4, 0), Segment(20, 22, 0, 0),
    ])


def test_oracle_scorer_passes_rows_through():
    g = chain_graph(4)
    s = OracleScorer(g)
    assert s.labels == [0, 1, 2, 3, 4]
    row = np.array([0, 0, 1.0, 0, 0])
    assert np.array_equal(s.probs(row), row)
    assert s.anomaly(row, 2) is None


def test_oracle_run_video_catches_skip():
    g = chain_graph(4)
    ann = tiny_video()
    lab = oracle.gt_label_sequence(ann, 1.0)
    assert lab.min() == 0 and set(np.unique(lab)) == {0, 1, 2, 4}  # -1 mapped to background
    rows = oracle.one_hot(lab, [0, *g.ids])
    assert rows.shape == (22, 5) and np.allclose(rows.sum(1), 1)
    r = run_video(g, OracleScorer(g), rows, ann, EvalConfig(), gt_omitted={3})
    assert r["step_acc"] == 1.0
    types = {e["type"] for e in r["events"]}
    assert "skipped" in types and 3 not in r["pred_steps"]


def test_corrupt():
    g = chain_graph(4)
    ann = tiny_video()
    lab = oracle.gt_label_sequence(ann, 1.0)
    rng = np.random.default_rng(0)
    assert np.array_equal(oracle.corrupt(lab, ann, 1.0, g.ids, 0.0, rng), lab)
    noisy = oracle.corrupt(lab, ann, 1.0, g.ids, 1.0, rng)
    assert len(noisy) == len(lab) and not np.array_equal(noisy, lab)
    assert np.array_equal(noisy[:3], lab[:3])  # background segments untouched


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("egoper_ob")
    make_dataset(d / "data", d / "emb", task="quesadilla")
    return EgoPER(d / "data", "quesadilla")


def test_oracle_and_baselines_end_to_end(synth, tmp_path):
    clean = oracle.run_oracle(synth, "test", noise=0.0)
    noisy = oracle.run_oracle(synth, "test", noise=0.5, seed=1)
    assert clean["live"]["step_frame_acc"] == 1.0
    assert clean["egoper"]["omission_acc"] == 1.0
    assert noisy["live"]["step_frame_acc"] < 1.0

    res = baselines.run_baselines(synth, "test")
    assert set(res) == {"never_alert", "fixed_time_loo", "fixed_time_testbest", "flag_all"}
    na = res["never_alert"]["live"]
    assert na["alert_recall"] == 0 and na["false_alerts_per_10min"] == 0
    assert res["never_alert"]["egoper"]["micro_AUC"] == 0.5
    ft = res["fixed_time_testbest"]
    assert all(v["n_alerts"] <= 1 for v in ft["per_video"])
    assert ft["live"]["alert_f1"] > 0
    assert all(v["n_alerts"] <= 1 for v in res["fixed_time_loo"]["per_video"])
    assert res["flag_all"]["egoper"]["EDA"] < res["never_alert"]["egoper"]["EDA"]

    out = tmp_path / "results"
    out.mkdir()
    (out / "oracle_quesadilla_noise0.json").write_text(json.dumps(clean, default=float))
    for k, v in res.items():
        (out / f"baseline_quesadilla_{k}.json").write_text(json.dumps(v, default=float))
    md, loaded = table.build_table(out, "quesadilla")
    assert len(loaded) == 5
    assert md.count("\n") == 1 + 5  # header, rule, 5 rows (no published row for quesadilla)
    assert md.index("never alert") < md.index("oracle steps, noise 0")


def test_table_published_row_and_vision_names(tmp_path):
    res = {"task": "tea", "n_videos": 2,
           "egoper": {"EDA": 0.7, "EDA_ci95": [0.6, 0.8], "micro_AUC": 0.55,
                      "omission_IoU": 0.2, "omission_acc": 0.5},
           "live": {"alert_precision": 0.5, "alert_recall": 0.5, "alert_f1": 0.5,
                    "detection_delay_s_median": 3.0, "false_alerts_per_10min": 2.0,
                    "step_frame_acc": 0.3, "decide_ms_p50": 0.1, "decide_ms_p95": 0.2}}
    (tmp_path / "tea_hybrid.json").write_text(json.dumps(res))
    (tmp_path / "tea_hybrid_nograph.json").write_text(json.dumps(res))
    (tmp_path / "junk.json").write_text("{not json")
    md, _ = table.build_table(tmp_path, "tea")
    lines = md.splitlines()
    assert lines[2].startswith("| EgoPED (published) | 56.0 | 66.0 |")
    assert "| SousVision hybrid | 70.0 [60.0, 80.0] | 55.0 |" in md
    assert lines[-1].startswith("| hybrid, no graph")
