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
from sousvision.tracker import TrackerConfig

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# The tuned defaults smooth more (ema 0.4) and confirm after 3 ticks, so even
# perfect one-hot input lags a few frames behind each step change. These tests
# check the oracle plumbing, not the tuning, so they pin the pre-tuning settings
# under which perfect recognition gives exactly perfect step accuracy.
PRE_TUNING = TrackerConfig(ema_alpha=0.6, enter_threshold=0.35, min_consecutive=2,
                           violation_min_prob=0.6, skip_prob_per_step=0.0,
                           soft_done_prob=0.0, max_skip_alert=0)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


oracle = load_script("run_oracle_eval")
plot_roc = load_script("plot_roc")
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
    r = run_video(g, OracleScorer(g), rows, ann, EvalConfig(), PRE_TUNING, gt_omitted={3})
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
    clean = oracle.run_oracle(synth, "test", noise=0.0, tracker_cfg=PRE_TUNING)
    noisy = oracle.run_oracle(synth, "test", noise=0.5, seed=1, tracker_cfg=PRE_TUNING)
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

    # official style and balanced EDA: a constant predictor is at 50 balanced
    assert res["never_alert"]["egoper"]["EDA_balanced"] == pytest.approx(0.5)
    assert res["flag_all"]["egoper"]["EDA_balanced"] == pytest.approx(0.5)
    lo, hi = clean["egoper"]["EDA_sweep_ci95"]
    assert lo <= clean["egoper"]["EDA_sweep"] <= hi
    assert "Omission" in clean["per_type"]["alert_recall"]
    entries = table.load_entries(out, "quesadilla")
    assert "Omission alert" in table.per_type_table(entries)
    paired = table.paired_table(entries, "oracle_quesadilla_noise0", n_boot=200)
    assert paired.count("\n") == 1 + 4 and "never alert" in paired


def test_table_published_row_and_vision_names(tmp_path):
    res = {"task": "tea", "n_videos": 2,
           "egoper": {"EDA": 0.7, "EDA_ci95": [0.6, 0.8], "micro_AUC": 0.55,
                      "omission_IoU": 0.2, "omission_acc": 0.5, "EDA_sweep": 0.7,
                      "EDA_sweep_ci95": [0.6, 0.8], "EDA_thr": 0.72, "EDA_balanced_sweep": 0.6,
                      "EDA_balanced_sweep_ci95": [0.5, 0.7], "micro_AUC_ci95": [0.5, 0.6]},
           "live": {"alert_precision": 0.5, "alert_recall": 0.5, "alert_f1": 0.5,
                    "alert_f1_ci95": [0.4, 0.6],
                    "detection_delay_s_median": 3.0, "false_alerts_per_10min": 2.0,
                    "step_frame_acc": 0.3, "decide_ms_p50": 0.1, "decide_ms_p95": 0.2}}
    (tmp_path / "tea_hybrid.json").write_text(json.dumps(res))
    (tmp_path / "tea_hybrid_nograph.json").write_text(json.dumps(res))
    (tmp_path / "junk.json").write_text("{not json")
    md, _ = table.build_table(tmp_path, "tea")
    lines = md.splitlines()
    assert lines[2].startswith("| EgoPED (published) | 56.0 | n/a | n/a | 66.0 |")
    assert ("| SousVision hybrid | 70.0 [60.0, 80.0] | 72.0 | 60.0 [50.0, 70.0] | "
            "55.0 [50.0, 60.0] |") in md
    assert "0.50 / 0.50 / 0.50 [0.40, 0.60]" in md
    assert lines[-1].startswith("| hybrid, no graph")


def test_split_counts_sweep_and_paired_bootstrap():
    from sousvision.egoper import metrics as M
    ga = np.array([0, 0, 1, 1, 1, 2, 2, 0])
    ge = np.array([0, 0, 0, 1, 1, 0, 0, 0], bool)  # step 1 has a normal then an error run
    c = M.eda_split_counts(ga, ge, np.zeros(8, bool))
    assert c.tolist() == [0, 1, 4, 4]  # 1 error segment missed, 4 normal ones right
    assert M.balanced_eda_from_counts(c) == 0.5
    sc = np.array([0, 0, 0, 0.9, 0, 0.4, 0, 0])
    sw = M.sweep_counts(ga, ge, sc)
    assert sw.shape == (41, 4)
    assert (sw == np.stack([M.eda_split_counts(ga, ge, sc >= t) for t in M.SWEEP_THRESHOLDS])).all()
    assert M.eda_from_counts(sw[20]).item() == 1.0  # threshold 0.5: only the error flagged
    vals = np.array([0.2, 0.4, 0.6, 0.8])
    same = M.paired_bootstrap(lambda i: vals[i].mean(), lambda i: vals[i].mean(), 4, n=200)
    assert same["diff"] == 0 and same["p"] == 1.0
    better = M.paired_bootstrap(lambda i: vals[i].mean() + 0.1, lambda i: vals[i].mean(), 4, n=200)
    assert better["diff"] == pytest.approx(0.1) and better["p"] == 0.0
    assert M.alert_f1_from_counts(np.array([0, 3, 2])) == 0.0


def test_oracle_seeds_pool_and_roc_svg(synth, tmp_path):
    one = oracle.run_oracle(synth, "test", noise=0.3, seed=0)
    pooled = oracle.run_oracle_seeds(synth, "test", 0.3, [0, 1, 2], n_boot=100)
    assert pooled["system"]["seeds"] == [0, 1, 2] and "seed_sd" in pooled
    n = len(one["per_video"])
    assert len(pooled["per_video"]) == n
    # counts pool three seeds per video: totals triple
    assert sum(v["alert_counts"][0] + v["alert_counts"][2] for v in pooled["per_video"]) ==         3 * sum(v["alert_counts"][0] + v["alert_counts"][2] for v in one["per_video"])
    lo, hi = pooled["egoper"]["EDA_balanced_sweep_ci95"]
    assert lo <= pooled["egoper"]["EDA_balanced_sweep"] <= hi
    clean = oracle.run_oracle_seeds(synth, "test", 0.0, [0, 1, 2])
    assert clean["system"]["seeds"] == [0]  # no noise: runs once

    (tmp_path / "oracle_quesadilla_noise0.json").write_text(json.dumps(clean, default=float))
    curves = [("oracle", "#eda100", clean["egoper"]["micro_AUC"],
               plot_roc._downsample(clean["roc"]["fpr"], clean["roc"]["tpr"]))]
    svg = plot_roc.render_svg(curves, "ROC")
    assert svg.startswith("<svg") and svg.count("<polyline") == 1 and "chance" in svg
    assert len(plot_roc._downsample(list(range(1000)), list(range(1000)), 100)) == 101
