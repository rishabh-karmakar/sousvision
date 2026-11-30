"""Calibrated anomaly score (scorer.PrototypeStats z_cal / slope) and the
calibration script's alert simulation. No data or GPU."""

import importlib.util
from pathlib import Path

import numpy as np

from sousvision.scorer import PrototypeScorer, PrototypeStats

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_anomaly.py"
spec = importlib.util.spec_from_file_location("calibrate_anomaly", SCRIPT)
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


def scorer(z_cal=None, slope=1.0):
    protos = {1: np.array([[1.0, 0.0]])}
    stats = {1: PrototypeStats(mean=0.0, std=0.1, z_cal=z_cal, slope=slope)}
    return PrototypeScorer([0, 1], protos, stats)


def emb_at_distance(d):
    """Unit vector whose cosine distance to [1, 0] is d."""
    c = 1.0 - d
    return np.array([c, np.sqrt(1 - c * c)])


def test_calibrated_midpoint_and_old_fallback(tmp_path):
    e = emb_at_distance(0.15)  # z = 1.5
    assert abs(scorer().z_score(e, 1) - 1.5) < 1e-6
    assert abs(scorer().anomaly(e, 1) - 1 / (1 + np.exp(0.5))) < 1e-6  # old: midpoint z = 2
    s = scorer(z_cal=1.5, slope=6.0)
    assert abs(s.anomaly(e, 1) - 0.5) < 1e-6  # calibrated: midpoint at z_cal
    assert s.anomaly(emb_at_distance(0.2), 1) > 0.9  # steep above it
    path = tmp_path / "p.npz"
    s.save(path)
    loaded = PrototypeScorer.load(path)
    assert loaded.stats[1].z_cal == 1.5 and loaded.stats[1].slope == 6.0
    scorer().save(tmp_path / "old.npz")  # uncalibrated files keep two numbers per step
    assert PrototypeScorer.load(tmp_path / "old.npz").stats[1].z_cal is None


def test_simulated_alerts_once_per_segment_and_never_on_background():
    guess = np.array([1, 1, 1, 1, 0, 0, 0, 2, 2, 2, 2])
    a = np.array([0.9, 0.9, 0.9, 0.9, 1, 1, 1, 0.9, 0.9, 0.1, 0.9])
    assert cal.simulate_alerts(guess, a, window=3, thr=0.8) == 1  # step 2's best 3 s mean is 0.63
    a[8:11] = 0.95
    assert cal.simulate_alerts(guess, a, window=3, thr=0.8) == 2
