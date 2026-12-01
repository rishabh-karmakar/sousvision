"""Causal graph alignment with an error state (sousvision.align)."""

import importlib.util
from pathlib import Path

import numpy as np

from helpers import chain_graph, probs_for
from sousvision.align import (AlignConfig, AlignGraph, AlignMonitor, DurationModel, OnlineAligner, SegmentConfig,
                              decode, fit_bundle, flag_segments, offline_decode, segment_scores, segments)
from sousvision.graph import Step, StepGraph


def _probs(graph, seq, p=0.9):
    labels = [0] + graph.ids
    return np.stack([probs_for(labels, s, p) for s in seq])


def test_state_space_follows_the_graph():
    g = StepGraph("t", [Step(i, str(i)) for i in (1, 2, 3)], [(1, 3), (2, 3)])  # 1 and 2 in any order
    ag = AlignGraph(g, AlignConfig())
    for done, cur in ag.states:
        if cur:
            assert cur not in done and g.ancestors(cur) <= done
    assert (frozenset({1, 2}), 3) in ag.index and (frozenset({1}), 3) not in ag.index


def test_clean_run_has_no_errors_and_follows_steps():
    g = chain_graph(3)
    seq = [0] * 3 + [1] * 5 + [2] * 5 + [3] * 5 + [0] * 2
    r = decode(AlignGraph(g, AlignConfig(theta=0.05, lag=2)), _probs(g, seq))
    assert not r["flags"].any()
    assert r["steps"].tolist() == seq


def test_repeat_is_explained_by_the_error_state():
    g = chain_graph(3)
    seq = [1] * 5 + [2] * 5 + [1] * 5 + [3] * 5  # step 1 again after step 2
    r = offline_decode(AlignGraph(g, AlignConfig(theta=0.05)), _probs(g, seq))
    assert r["flags"][10:15].all()
    assert not r["flags"][:10].any() and not r["flags"][15:].any()


def test_uncertain_frames_become_errors_only_below_theta():
    g = chain_graph(2)
    labels = [0] + g.ids
    probs = _probs(g, [1] * 6 + [2] * 6)
    probs[3:5] = 1.0 / len(labels)  # flat: no step explains these frames
    low = offline_decode(AlignGraph(g, AlignConfig(theta=0.01)), probs)
    high = offline_decode(AlignGraph(g, AlignConfig(theta=0.5, enter=0.5)), probs)
    assert not low["flags"].any()
    assert high["flags"][3:5].all() and high["flags"].sum() == 2


def test_lag_zero_equals_stepping_online():
    g = chain_graph(3)
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=30)
    ag = AlignGraph(g, AlignConfig(theta=0.2, lag=0))
    r = decode(ag, probs)
    al = OnlineAligner(ag)
    emis = ag.emissions(probs)
    for t in range(len(probs)):
        al.step(emis[t])
        s, err, _ = al.best()
        assert err == r["flags"][t] and ag.step_of[s] == r["steps"][t]


def test_full_lag_equals_offline_viterbi():
    g = chain_graph(3)
    probs = np.random.default_rng(1).dirichlet(np.ones(4), size=25)
    ag = AlignGraph(g, AlignConfig(theta=0.2))
    a, b = decode(ag, probs, lag=25), offline_decode(ag, probs)
    assert (a["flags"] == b["flags"]).all() and (a["steps"] == b["steps"]).all()


def test_segments_merge_short_runs():
    assert segments(np.array([1, 1, 1, 2, 1, 1, 3, 3, 3]), 2) == [(1, 0, 6), (3, 6, 9)]


def test_duration_model_z():
    d = DurationModel.fit([np.array([0, 1, 1, 1, 1, 2, 2]), np.array([1, 1, 1, 1, 2, 2, 0])])
    assert abs(d.z(1, 4.0)) < 1e-9 and d.z(1, 16.0) > 5 and d.z(9, 3.0) == 0.0


def test_segment_score_paints_whole_segment_and_alerts_causally():
    g = chain_graph(2)
    labels = [0] + g.ids
    probs = _probs(g, [1] * 6 + [2] * 6)
    probs[6:12] = 1.0 / 3  # step 2 looks wrong: low probability of the expected step
    dec = {"steps": np.array([1] * 6 + [2] * 6), "flags": np.zeros(12, bool)}
    dur = DurationModel.fit([np.array([1] * 6 + [2] * 6)])
    segs = segment_scores(dec, probs, labels, dur, SegmentConfig(1.0, 1.0, 0.0, min_len=2))
    assert [(s["start"], s["end"], s["step"]) for s in segs] == [(0, 6, 1), (6, 12, 2)]
    flags, alerts = flag_segments(segs, 12, threshold=0.5)
    assert flags.tolist() == [False] * 6 + [True] * 6
    assert alerts == [6.0]  # first frame of the segment already crosses


def _bundle(graph, threshold=0.5, lag=2):
    labels = [0] + graph.ids
    norm = [np.array([0] * 2 + [s for s in graph.ids for _ in range(k)] + [0] * 2) for k in (5, 7, 9)]
    probs = [np.stack([probs_for(labels, int(x), 0.9) for x in y]) for y in norm]
    b = fit_bundle(graph, probs, norm, AlignConfig(theta=0.2, lag=lag), SegmentConfig(1.0, 1.0, 0.15), 0.9,
                   fold_of=[0, 1, 2])
    b["threshold"] = threshold
    return b


def test_monitor_matches_offline_segments_and_scores():
    g = chain_graph(4)
    probs = np.random.default_rng(3).dirichlet(np.ones(5) * 0.3, size=60)
    b = _bundle(g)
    mon = AlignMonitor(g, b)
    for t, p in enumerate(probs):
        mon.update(float(t), p)
    mon.finalize()
    off = segment_scores(decode(mon.ag, probs), probs, mon.labels, mon.dur, mon.seg_cfg)
    assert [(c["step"], c["start"], c["end"]) for c in mon.closed] == [(s["step"], s["start"], s["end"]) for s in off]
    assert np.allclose([c["score"] for c in mon.closed], [s["score"] for s in off])
    assert mon.flags == decode(mon.ag, probs)["flags"].tolist()


def test_pipeline_raises_alignment_alert_on_a_wrong_looking_step():
    from sousvision.pipeline import SousVision
    from sousvision.scorer import ScriptedScorer
    from sousvision.tracker import EventType

    g = chain_graph(3)
    labels = [0] + g.ids
    mon = AlignMonitor(g, _bundle(g, threshold=0.45))
    sv = SousVision(g, ScriptedScorer(g), recovery=False, aligner=mon)
    seq = [1] * 6 + [2] * 6 + [3] * 6
    alerts = []
    for t, s in enumerate(seq):
        p = probs_for(labels, s, 0.9)
        if 6 <= t < 12:  # step 2 happens, but the recogniser is unsure what it is
            p = np.array([0.15, 0.2, 0.35, 0.3])
        alerts += [e for e in sv.process_probs(p, float(t)).events if e.type is EventType.ANOMALY]
    alerts += [e for e in sv.finalize(18.0) if e.type is EventType.ANOMALY]
    assert len(alerts) == 1 and alerts[0].step_id == 2 and 8 <= alerts[0].t <= 14
    assert "Step 2" in alerts[0].message or "step 2" in alerts[0].message
    assert sv.state()["align"]["threshold"] == 0.45
    assert any(e["type"] == "anomaly" for e in sv.state()["events"])


def test_bundle_round_trip_and_label_check(tmp_path):
    import json
    g = chain_graph(3)
    b = _bundle(g)
    path = tmp_path / "clf.align.json"
    path.write_text(json.dumps(b))
    mon = AlignMonitor.load(path, g)
    assert mon.threshold == b["threshold"] and mon.dur.mu == {int(k): v for k, v in b["durations"]["mu"].items()}
    try:
        AlignMonitor(chain_graph(4), b)
    except ValueError:
        pass
    else:
        raise AssertionError("label mismatch not caught")


def test_eval_script_imports():
    spec = importlib.util.spec_from_file_location(
        "eval_align", Path(__file__).resolve().parents[1] / "scripts" / "eval_align.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    grids = {t: {"grid": {"a": {"ED_F1@0.5": x, "weights": "miss"}, "b": {"ED_F1@0.5": y, "weights": "drop"}}}
             for t, x, y in (("t1", 0.9, 0.1), ("t2", 0.8, 0.2), ("t3", 0.0, 1.0))}
    assert mod.loto("t3", grids)["key"] == "a"   # chosen on the other tasks, not on t3
    assert mod.best_own("t3", grids)["key"] == "b"
