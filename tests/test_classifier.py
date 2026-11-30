import numpy as np

from sousvision.classifier import ClassifierScorer, causal_pool
from sousvision.pipeline import SousVision

from helpers import chain_graph


def clustered_video(rng, labels, per=6, d=16):
    """Frames whose embedding is a noisy copy of a per label centre."""
    centres = {lab: rng.normal(size=d) for lab in [0, 1, 2, 3]}
    e = np.stack([centres[lab] + 0.3 * rng.normal(size=d) for lab in labels for _ in range(per)])
    return e.astype(np.float32), np.repeat(labels, per)


def test_causal_pool_only_looks_back():
    x = np.eye(4, dtype=np.float32)
    p = causal_pool(x, 2)
    assert np.allclose(p[0], x[0])
    assert np.allclose(p[1], (x[0] + x[1]) / np.linalg.norm(x[0] + x[1]))
    assert p[3, 0] == 0  # frame 0 is outside the window of frame 3


def test_fit_predicts_and_live_matches_batch(tmp_path):
    rng = np.random.default_rng(0)
    vids = [clustered_video(rng, [0, 1, 2, 3, 0]) for _ in range(3)]
    s = ClassifierScorer.fit([0, 1, 2, 3], [v[0] for v in vids], [v[1] for v in vids], window=3)
    e, y = vids[0]
    batch = s.probs_batch(e)
    assert (np.array(s.labels)[batch.argmax(1)] == y).mean() > 0.8
    s.reset()
    live = np.stack([s.probs(x) for x in e])
    assert np.allclose(live, batch, atol=1e-6)
    path = tmp_path / "c.joblib"
    s.save(path)
    s2 = ClassifierScorer.load(path)
    assert np.allclose(s2.probs_batch(e), batch) and s2.anomaly(e[0], 1) is not None


def test_untrained_label_gets_zero_and_pipeline_resets_pool():
    rng = np.random.default_rng(1)
    e, y = clustered_video(rng, [0, 1, 2])  # step 3 never seen in training
    s = ClassifierScorer.fit([0, 1, 2, 3], [e], [y], window=4, with_anomaly=False)
    assert np.allclose(s.probs_batch(e)[:, 3], 0)
    s.probs(e[0])
    SousVision(chain_graph(3), s)  # labels [0, 1, 2, 3]
    assert len(s._buf) == 0
