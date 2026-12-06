"""Weak evidence before skip alerts, and tracker settings from env vars and files."""

import json

import numpy as np
import pytest

from sousvision.factory import temperatures
from sousvision.tracker import EventType, OnlineTracker, TrackerConfig

from helpers import RULES, chain_graph, probs_for

# untuned settings with every new knob off, so each test isolates one mechanism
OFF = RULES.to_dict()


def weak(labels, label, p=0.3):
    """Background on top, `label` well below the entry threshold: a short, weak read."""
    out = np.full(len(labels), (1 - 0.5 - p) / (len(labels) - 2))
    out[0], out[labels.index(label)] = 0.5, p
    return out


def run(tracker, frames):
    """frames: a label (strong read) or a ('weak', label) tuple per tick."""
    ev = []
    for i, f in enumerate(frames):
        p = weak(tracker.labels, f[1]) if isinstance(f, tuple) else probs_for(tracker.labels, f)
        ev += tracker.update(float(i), p)
    return ev + tracker.finalize(float(len(frames)))


def alerts(events):
    return [e.type for e in events if e.is_error]


def test_weak_peak_counts_as_done():
    seq = [1, 1, 1, ("w", 2), ("w", 2), 3, 3, 3]
    old = OnlineTracker(chain_graph(3), TrackerConfig(**OFF))
    assert alerts(run(old, seq)) == [EventType.SKIPPED, EventType.OMITTED]

    t = OnlineTracker(chain_graph(3), TrackerConfig(**{**OFF, "soft_done_prob": 0.2}))
    assert alerts(run(t, seq)) == []
    assert t.step_status()[2] == "done" and 2 in t.inferred
    assert t.predicted_steps() == {1, 2, 3}


def test_real_omission_still_alerts_with_soft_evidence_on():
    t = OnlineTracker(chain_graph(3), TrackerConfig(**{**OFF, "soft_done_prob": 0.2}))
    ev = run(t, [1, 1, 1, 3, 3, 3])
    assert alerts(ev) == [EventType.SKIPPED, EventType.OMITTED]
    assert ev[[e.type for e in ev].index(EventType.SKIPPED)].related == [2]


def test_weak_peak_before_its_predecessor_does_not_count():
    t = OnlineTracker(chain_graph(3), TrackerConfig(**{**OFF, "soft_done_prob": 0.2}))
    assert EventType.SKIPPED in alerts(run(t, [("w", 2), ("w", 2), 0, 1, 1, 1, 3, 3, 3]))


def test_inferred_step_seen_later_is_not_a_repeat():
    t = OnlineTracker(chain_graph(3), TrackerConfig(**{**OFF, "soft_done_prob": 0.2}))
    ev = run(t, [1, 1, 1, ("w", 2), ("w", 2), 3, 3, 3, 2, 2, 2])
    assert alerts(ev) == []
    assert 2 not in t.inferred and set(t.step_status().values()) == {"done"}


def test_skipped_step_with_weak_evidence_later_is_not_omitted():
    t = OnlineTracker(chain_graph(3), TrackerConfig(**{**OFF, "soft_done_prob": 0.2}))
    ev = run(t, [1, 1, 1, 3, 3, 3, ("w", 2), ("w", 2), 0])
    assert alerts(ev) == [EventType.SKIPPED]
    assert t.step_status()[2] == "late" and 2 in t.predicted_steps()


def test_skip_naming_many_steps_is_treated_as_a_recognition_gap():
    seq = [1, 1, 1, 5, 5, 5]
    t = OnlineTracker(chain_graph(5), TrackerConfig(**{**OFF, "max_skip_alert": 2}))
    assert alerts(run(t, seq)) == []
    assert t.inferred == {2, 3, 4}
    t = OnlineTracker(chain_graph(5), TrackerConfig(**{**OFF, "max_skip_alert": 3}))
    assert alerts(run(t, seq))[0] is EventType.SKIPPED


def test_one_skipped_step_still_alerts_under_the_limit():
    t = OnlineTracker(chain_graph(4), TrackerConfig(**{**OFF, "max_skip_alert": 1}))
    assert alerts(run(t, [1, 1, 1, 3, 3, 3]))[0] is EventType.SKIPPED


def test_bigger_skips_need_more_confidence():
    def feed(per_step):
        t = OnlineTracker(chain_graph(4), TrackerConfig(**{**OFF, "skip_prob_per_step": per_step}))
        ev = []
        for i in range(3):
            ev += t.update(float(i), probs_for(t.labels, 1))
        for i in range(3, 12):  # step 4 seen at 0.75, steps 2 and 3 missing
            ev += t.update(float(i), probs_for(t.labels, 4, p=0.75))
        return t, alerts(ev)

    _, ev = feed(0.1)    # needs 0.6 + 0.1 = 0.7
    assert ev == [EventType.SKIPPED]
    t, ev = feed(0.2)    # needs 0.8: held
    assert ev == [] and t.n_held > 0 and t.active == 1


def test_config_from_env_and_file(tmp_path):
    env = {"SOUSVISION_ENTER_THRESHOLD": "0.3", "SOUSVISION_MIN_CONSECUTIVE": "3"}
    cfg = TrackerConfig.from_env(env)
    assert cfg.enter_threshold == 0.3 and cfg.min_consecutive == 3
    assert isinstance(cfg.min_consecutive, int)
    assert TrackerConfig.from_env(env, enter_threshold=0.4, ema_alpha=None).enter_threshold == 0.4

    f = tmp_path / "tuned.json"
    f.write_text(json.dumps({"tracker": {"soft_done_prob": 0.15, "max_skip_alert": 2},
                             "text_temperature": 0.02, "proto_temperature": 0.004}))
    env = {"SOUSVISION_TRACKER_CONFIG": str(f), "SOUSVISION_MAX_SKIP_ALERT": "1"}
    cfg = TrackerConfig.from_env(env)
    assert cfg.soft_done_prob == 0.15 and cfg.max_skip_alert == 1  # env beats the file
    assert temperatures(env) == (0.02, 0.004)
    assert temperatures({**env, "SOUSVISION_TEXT_TEMPERATURE": "0.05"}) == (0.05, 0.004)

    with pytest.raises(ValueError):
        TrackerConfig.coerce({"enter_treshold": 0.3})


def test_tracker_without_config_reads_env(monkeypatch):
    monkeypatch.setenv("SOUSVISION_ENTER_THRESHOLD", "0.42")
    assert OnlineTracker(chain_graph(2)).cfg.enter_threshold == 0.42


def test_cli_flags_override_env(monkeypatch):
    import argparse
    monkeypatch.setenv("SOUSVISION_EMA_ALPHA", "0.5")
    ap = argparse.ArgumentParser()
    TrackerConfig.add_cli_args(ap)
    cfg = TrackerConfig.from_args(ap.parse_args(["--min-consecutive", "3"]))
    assert cfg.ema_alpha == 0.5 and cfg.min_consecutive == 3


def test_default_settings_are_quiet_on_a_clean_run_and_catch_a_skip():
    clean = [0] * 3 + [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6 + [0] * 3
    t = OnlineTracker(chain_graph(4))  # tuned defaults
    assert alerts(run(t, clean)) == [] and t.predicted_steps() == {1, 2, 3, 4}
    t = OnlineTracker(chain_graph(4))
    ev = run(t, [0] * 3 + [1] * 6 + [3] * 6 + [4] * 6)
    assert alerts(ev) == [EventType.SKIPPED, EventType.OMITTED] and 2 not in t.started


def test_presets_per_recogniser(monkeypatch):
    from sousvision.tracker import TrackerConfig
    for var in [k for k in __import__("os").environ if k.startswith("SOUSVISION_")]:
        monkeypatch.delenv(var)
    tuned = TrackerConfig.for_scorer("classifier")
    assert tuned == TrackerConfig()  # class defaults are the classifier tuning
    assert TrackerConfig.for_scorer("oracle") == tuned
    for kind in ("text", "proto", "hybrid", "scripted", "other"):
        c = TrackerConfig.for_scorer(kind)
        assert (c.ema_alpha, c.enter_threshold, c.min_consecutive, c.skip_prob_per_step) == \
            (0.6, 0.35, 2, 0.0)
    # env overrides still win over the preset
    monkeypatch.setenv("SOUSVISION_ENTER_THRESHOLD", "0.5")
    assert TrackerConfig.for_scorer("text").enter_threshold == 0.5
    assert TrackerConfig.for_scorer("classifier").enter_threshold == 0.5


def test_pipeline_picks_preset_from_scorer(monkeypatch):
    import numpy as np
    from helpers import chain_graph
    from sousvision.classifier import ClassifierScorer
    from sousvision.pipeline import SousVision
    from sousvision.scorer import ScriptedScorer
    from sousvision.tracker import TrackerConfig
    for var in [k for k in __import__("os").environ if k.startswith("SOUSVISION_")]:
        monkeypatch.delenv(var)
    g = chain_graph(3)
    assert SousVision(g, ScriptedScorer(g)).tracker.cfg == TrackerConfig.for_scorer("scripted")
    rng = np.random.default_rng(0)
    e, y = rng.normal(size=(40, 8)).astype(np.float32), np.repeat([0, 1, 2, 3], 10)
    clf = ClassifierScorer.fit([0, 1, 2, 3], [e], [y], window=1, with_anomaly=False)
    assert SousVision(g, clf).tracker.cfg == TrackerConfig()
    pinned = TrackerConfig(enter_threshold=0.9)
    assert SousVision(g, clf, tracker_cfg=pinned).tracker.cfg is pinned


def test_zero_shot_preset_gap_vs_skip(monkeypatch):
    """Text preset: an unseen run of middle steps before a confident later step is a
    recognition gap (no alerts), but one or two missing steps still alert."""
    from helpers import chain_graph
    from sousvision.tracker import EventType, OnlineTracker, TrackerConfig
    for var in [k for k in __import__("os").environ if k.startswith("SOUSVISION_")]:
        monkeypatch.delenv(var)
    cfg = TrackerConfig.for_scorer("text")
    t = OnlineTracker(chain_graph(6), cfg)  # 2..5 never confirmed, then 6
    ev = run(t, [1] * 6 + [6] * 6)
    assert alerts(ev) == [] and t.predicted_steps() >= {1, 6}
    t = OnlineTracker(chain_graph(6), cfg)  # only 2 missing: a real skip
    ev = run(t, [1] * 6 + [3] * 6 + [4] * 6 + [5] * 6 + [6] * 6)
    assert EventType.SKIPPED in alerts(ev)
