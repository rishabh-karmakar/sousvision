import numpy as np

from sousvision.error_text import (ADDITION, Calibration, ErrorTextBank, ErrorTextDetector,
                                   ErrorTextScorer, OracleStepScorer, causal_max_filter,
                                   er_metrics, pool_causal, segment_type_accuracy, with_one_hot)
from sousvision.pipeline import SousVision

from helpers import chain_graph

D = 32


def unit(v):
    return v / np.linalg.norm(v)


def make_bank(tmp_path, rng, steps=(1, 2, 3)):
    """Text features saved with GTG2Vid's file names, including a capitalised one."""
    nd, ed = tmp_path / "normal", tmp_path / "error"
    nd.mkdir()
    ed.mkdir()
    normal = {k: unit(rng.normal(size=D)) for k in steps}
    errors = {k: {t: unit(rng.normal(size=D)) for t in (1, 2, 3)} for k in steps}
    for k in steps:
        np.save(nd / f"Action_{k}.npy", normal[k].astype(np.float32))
        for t in (1, 2, 3):
            for j in (1, 2):
                v = unit(errors[k][t] + 0.05 * rng.normal(size=D))
                name = f"Action_{k}_type_{t}_{j}.npy" if (k, t, j) == (1, 1, 1) else f"action_{k}_type_{t}_{j}.npy"
                np.save(ed / name, v.astype(np.float32))
    add = unit(rng.normal(size=D))
    for j in (1, 2):
        np.save(ed / f"action_-1_type_4_{j}.npy", unit(add + 0.05 * rng.normal(size=D)).astype(np.float32))
    return ErrorTextBank.load(nd, ed), normal, errors, add


def test_bank_parses_names_and_types(tmp_path):
    bank, normal, _, _ = make_bank(tmp_path, np.random.default_rng(0))
    assert sorted(bank.normal) == [1, 2, 3]
    assert sorted(bank.errors[1]) == [1, 2, 3] and bank.errors[1][1].shape == (2, D)
    assert bank.additions.shape == (2, D)
    Dm, types = bank.descriptions(2)
    assert len(Dm) == 8 and list(types).count(ADDITION) == 2
    assert np.allclose(bank.normal[1], normal[1], atol=1e-6)


def test_pool_is_causal():
    x = np.eye(5, dtype=np.float32)
    p = pool_causal(x, 3)
    assert np.allclose(p[0], x[0]) and p[4, 1] == 0 and p[1, 2] == 0


def test_error_frames_score_higher_and_type_is_recovered(tmp_path):
    rng = np.random.default_rng(1)
    bank, normal, errors, add = make_bank(tmp_path, rng)
    noise = lambda: 0.3 * rng.normal(size=D)  # noqa: E731
    normal_frames = np.stack([unit(normal[2] + noise()) for _ in range(40)])
    slip_frames = np.stack([unit(errors[2][2] + 0.5 * normal[2] + noise()) for _ in range(40)])
    add_frames = np.stack([unit(add + noise()) for _ in range(40)])
    for v in ("joint_max", "joint_mean", "diff_max", "diff_mean", "err_max"):
        det = ErrorTextDetector(bank, v, window=1)
        steps = np.full(40, 2)
        rn, _ = det.score_video(normal_frames, steps)
        rs, ts = det.score_video(slip_frames, steps)
        ra, ta = det.score_video(add_frames, steps)
        assert np.median(rs) > np.median(rn), v
        if v.startswith(("diff", "err")):  # the joint product of random vectors is not type specific
            assert (ts == 2).mean() > 0.7, v
            assert (ta == ADDITION).mean() > 0.7, v
    det = ErrorTextDetector(bank, "joint_max", 1)
    raw, typ = det.score_video(normal_frames[:3], np.array([0, 2, 9]))
    assert np.isnan(raw[0]) and np.isnan(raw[2]) and typ[0] == 0 and np.isfinite(raw[1])


def test_calibration_quantile_and_vectorised_matches_scalar():
    rng = np.random.default_rng(2)
    raw = np.r_[rng.normal(0, 1, 500), rng.normal(5, 2, 500)]
    steps = np.r_[np.full(500, 1), np.full(500, 2)]
    cal = Calibration.fit(raw, steps, quantile=0.9, slope=2.0)
    a = cal.anomaly_frames(raw, steps)
    assert abs((a[:500] >= 0.5).mean() - 0.1) < 0.02 and abs((a[500:] >= 0.5).mean() - 0.1) < 0.02
    assert np.isclose(a[3], cal.anomaly(raw[3], 1)) and np.isnan(cal.anomaly_frames(raw[:1], [0])[0])
    assert np.isclose(cal.anomaly(cal.pooled_cal, 7), 0.5)  # unseen step uses pooled values


def test_scorer_live_matches_offline_and_resets(tmp_path):
    rng = np.random.default_rng(3)
    bank, normal, errors, _ = make_bank(tmp_path, rng)
    graph = chain_graph(3)
    labels = [0] + graph.ids
    e = np.stack([unit(normal[1 + (i // 6) % 3] + 0.3 * rng.normal(size=D)) for i in range(18)])
    y = np.array([1 + (i // 6) % 3 for i in range(18)])
    det = ErrorTextDetector(bank, "joint_max", window=3)
    raw, _ = det.score_video(e, y)
    cal = Calibration.fit(raw, y, 0.9, 1.0, min_frames=1)
    sc = ErrorTextScorer(OracleStepScorer(labels, D), det, cal)
    x = with_one_hot(e, y, labels)
    sc.reset()
    live = []
    for row, k in zip(x, y):
        p = sc.probs(row)
        assert labels[int(np.argmax(p))] == k
        live.append(sc.anomaly(row, int(k)))
    assert np.allclose(live, cal.anomaly_frames(raw, y))
    assert len(sc.history[-1]["type"]) == 18 and sc.history[-1]["anomaly"][0] is not None
    SousVision(graph, sc)  # the pipeline resets the pooling buffer and opens a new log
    assert len(sc._buf) == 0 and sc.history[-1]["type"] == []
    assert sc.anomaly(x[0], 1) is None  # nothing seen since reset


def test_with_one_hot_maps_unknown_to_background():
    x = with_one_hot(np.ones((4, 2)), np.array([1, -1, 2]), [0, 1, 2])
    assert x.shape == (4, 5)
    assert x[0, 3] == 1 and x[1, 2] == 1 and x[3, 2] == 1 and x[2, 4] == 1


def test_er_metrics_and_type_accuracy():
    gt = [np.array([0, 1, 1, 0, 2, 2, 0, 4, 4])]
    perfect = er_metrics(gt, gt)
    assert perfect["EAcc"] == 1.0 and perfect["w-F1@0"] == 1.0
    naive = er_metrics(gt, [np.where(gt[0] > 0, 1, 0)])  # all errors called modification
    assert naive["EAcc"] == 1 / 3 and naive["per_type"]["Modification"]["F1@0"] < 1
    # a prediction not touching any segment of its type is a false positive (IoU must be > 0)
    off = er_metrics([np.array([2, 2, 0, 0])], [np.array([0, 0, 2, 0])])
    assert off["per_type"]["Slip"]["F1@0"] == 0
    acc = segment_type_accuracy(gt, [np.array([0, 1, 2, 0, 2, 2, 0, 1, 1])])
    assert acc["n_segments"] == 3 and np.isclose(acc["accuracy"], 2 / 3)


def test_causal_max_filter_only_uses_past_flagged_frames():
    types = np.array([1, 2, 2, 3, 3, 3])
    flagged = np.array([1, 1, 1, 0, 1, 1], bool)
    out = causal_max_filter(types, flagged, 3)
    assert list(out) == [1, 2, 2, 0, 3, 3]
