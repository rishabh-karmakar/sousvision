from dataclasses import replace

from sousvision.graph import Step, StepGraph
from sousvision.tracker import EventType, OnlineTracker

from helpers import RULES, chain_graph, probs_for, run_sequence


def errors(events):
    return [e for e in events if e.is_error]


def test_correct_run_has_no_errors():
    t = OnlineTracker(chain_graph(3), RULES)
    ev = run_sequence(t, [0, 0, 1, 1, 1, 0, 2, 2, 2, 3, 3, 3, 0])
    assert errors(ev) == []
    assert t.predicted_steps() == {1, 2, 3}
    assert set(t.step_status().values()) == {"done"}


def test_skipped_then_omitted():
    t = OnlineTracker(chain_graph(3), RULES)
    ev = run_sequence(t, [1, 1, 1, 3, 3, 3])
    types = [e.type for e in errors(ev)]
    assert types == [EventType.SKIPPED, EventType.OMITTED]
    skipped = errors(ev)[0]
    assert skipped.step_id == 3 and skipped.related == [2]
    assert skipped.t == 4  # confirmed after min_consecutive = 2 ticks


def test_skipped_then_done_late_is_out_of_order():
    t = OnlineTracker(chain_graph(3), RULES)
    ev = run_sequence(t, [1, 1, 3, 3, 3, 2, 2, 2])
    types = [e.type for e in errors(ev)]
    assert types == [EventType.SKIPPED, EventType.OUT_OF_ORDER]
    assert t.step_status()[2] == "late"


def test_repeat_after_another_step():
    t = OnlineTracker(chain_graph(3), RULES)
    ev = run_sequence(t, [1, 1, 1, 2, 2, 2, 1, 1, 1, 3, 3])
    assert [e.type for e in errors(ev)] == [EventType.REPEATED]


def test_short_pause_is_not_a_repeat():
    t = OnlineTracker(chain_graph(2), RULES)
    ev = run_sequence(t, [1, 1, 1, 0, 0, 0, 1, 1, 2, 2, 2])
    assert errors(ev) == []


def test_repeatable_step_not_flagged():
    t = OnlineTracker(chain_graph(3, repeatable=(2,)), RULES)
    ev = run_sequence(t, [1, 1, 2, 2, 3, 3, 2, 2, 3, 3])
    assert errors(ev) == []


def test_single_frame_flicker_ignored():
    t = OnlineTracker(chain_graph(3), RULES)
    ev = run_sequence(t, [1, 1, 1, 3, 1, 1, 2, 2, 2, 3, 3])
    assert errors(ev) == []


def test_parallel_branches_any_order_ok():
    g = StepGraph("par", [Step(i, str(i)) for i in range(1, 5)], [(1, 3), (2, 3), (3, 4)])
    for seq in ([1, 1, 2, 2, 3, 3, 4, 4], [2, 2, 1, 1, 3, 3, 4, 4]):
        assert errors(run_sequence(OnlineTracker(g, RULES), seq)) == []


def test_anomaly_event():
    t = OnlineTracker(chain_graph(2), replace(RULES, anomaly_threshold=0.8))
    ev = []
    for i in range(6):
        ev += t.update(i, probs_for(t.labels, 1), anomaly=0.95 if i >= 3 else 0.1)
    assert [e.type for e in errors(ev)] == [EventType.ANOMALY]


def test_frame_predictions_mark_error_segment():
    """By default the step that revealed a skip is painted; FRAME_ERROR_TAGS skips it."""
    from sousvision.tracker import FRAME_ERROR_TAGS
    t = OnlineTracker(chain_graph(3), RULES)
    ev = run_sequence(t, [1, 1, 1, 3, 3, 3])
    assert EventType.SKIPPED in [e.type for e in errors(ev)]
    labels, err = t.frame_predictions(fps=1.0, n_frames=6)
    assert labels.tolist() == [1, 1, 1, 3, 3, 3]
    assert err.tolist() == [False, False, False, True, True, True]
    _, own = t.frame_predictions(fps=1.0, n_frames=6, paint=FRAME_ERROR_TAGS)
    assert not own.any()


def test_frame_predictions_paint_a_repeat():
    t = OnlineTracker(chain_graph(3), RULES)
    run_sequence(t, [1, 1, 1, 2, 2, 2, 1, 1, 1])
    _, err = t.frame_predictions(fps=1.0, n_frames=9)
    assert err.tolist() == [False] * 6 + [True] * 3


def test_low_confidence_violation_is_held():
    """A blurry, uncertain read of a later step should not raise a skip alert."""
    t = OnlineTracker(chain_graph(3), replace(RULES, violation_min_prob=0.7))
    ev = []
    for i in range(3):
        ev += t.update(i, probs_for(t.labels, 1, p=0.9))
    for i in range(3, 6):  # step 3 seen, but only at 0.5 confidence
        ev += t.update(i, probs_for(t.labels, 3, p=0.5))
    assert errors(ev) == [] and t.n_held > 0


def feed(tracker, sequence):
    for i, lab in enumerate(sequence):
        tracker.update(float(i), probs_for(tracker.labels, lab))


def test_next_steps_follow_the_graph():
    # 1 -> 2 -> 4 and 1 -> 3 -> 4: after step 1 both branches are open
    g = StepGraph("branch", [Step(i, f"step {i}") for i in range(1, 5)],
                  [(1, 2), (1, 3), (2, 4), (3, 4)])
    t = OnlineTracker(g, RULES)
    assert t.next_steps() == [1]
    feed(t, [1, 1, 1])
    assert t.next_steps() == [2, 3]  # shown while step 1 is still active
    feed(t, [2, 2, 2])
    assert t.next_steps() == [3]


def test_next_steps_put_skipped_steps_first():
    t = OnlineTracker(chain_graph(4), RULES)
    feed(t, [1, 1, 1, 3, 3, 3])  # skips 2
    assert t.next_steps() == [2, 4]
