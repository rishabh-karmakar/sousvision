import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sousvision.pipeline import SousVision  # noqa: E402
from sousvision.temporal import TemporalConfig, TemporalScorer, build_model, predict  # noqa: E402

from helpers import chain_graph  # noqa: E402

LABELS = [0, 1, 2, 3]


def video(rng, order, per=8, d=12, centres=None):
    """Frames are noisy copies of a per label centre; label -1 marks an ignored frame."""
    centres = centres if centres is not None else {lab: rng.normal(size=d) for lab in LABELS}
    e = np.stack([centres[lab] + 0.4 * rng.normal(size=d) for lab in order for _ in range(per)])
    return e.astype(np.float32), np.repeat(order, per), centres


@pytest.mark.parametrize("cfg", [
    TemporalConfig(layers=3, width=8, dropout=0, in_dropout=0),
    TemporalConfig(layers=3, width=8, attn_window=5, heads=2, stages=2, refine_layers=2),
    TemporalConfig(layers=4, width=8, max_dilation=4, attn_window=3, heads=2),
])
def test_causal_no_future_and_live_equals_offline(cfg):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = build_model(cfg, 12, len(LABELS)).eval()
    e = rng.normal(size=(60, 12)).astype(np.float32)  # longer than the receptive field
    assert cfg.receptive_field() < 60
    p = predict(model, e)
    # changing the future leaves the past unchanged
    e2 = e.copy()
    e2[40:] = rng.normal(size=(20, 12))
    assert np.allclose(predict(model, e2)[:40], p[:40], atol=1e-6)
    # live, one frame at a time through a rolling buffer, equals offline
    s = TemporalScorer(LABELS, model, cfg)
    live = np.stack([s.probs(x) for x in e])
    assert np.allclose(live, p, atol=1e-5)
    assert np.allclose(s.probs_batch(e), p, atol=1e-6)
    s.reset()
    assert np.allclose(np.stack([s.probs(x) for x in e[:10]]), p[:10], atol=1e-5)
    assert s.anomaly(e[0], 1) is None


def test_fit_learns_masks_ignored_frames_and_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    e0, y0, c = video(rng, [0, 1, 2, 3, 0])
    vids = [video(rng, [0, 1, 2, 3, 0], centres=c) for _ in range(4)]
    E = [e0] + [v[0] for v in vids]
    Y = [y0.copy()] + [v[1] for v in vids]
    Y[0][:8] = -1  # error / unknown frames are ignored
    Y[1][8:16] = 7  # a label outside the label set is ignored too
    cfg = TemporalConfig(layers=3, width=16, attn_window=4, heads=2)
    s = TemporalScorer.fit(LABELS, E, Y, cfg, epochs=80, lr=5e-3, device="cpu")
    et, yt, _ = video(rng, [0, 1, 2, 3, 0], centres=c)
    p = s.probs_batch(et)
    assert (np.array(LABELS)[p.argmax(1)] == yt).mean() > 0.8
    path = tmp_path / "m.pt"
    s.save(path)
    s2 = TemporalScorer.load(path)
    assert s2.labels == LABELS and np.allclose(s2.probs_batch(et), p, atol=1e-6)


def test_pipeline_resets_buffer():
    cfg = TemporalConfig(layers=2, width=8)
    s = TemporalScorer(LABELS, build_model(cfg, 6, 4), cfg)
    s.probs(np.ones(6, np.float32))
    SousVision(chain_graph(3), s)  # labels [0, 1, 2, 3]
    assert len(s._buf) == 0
