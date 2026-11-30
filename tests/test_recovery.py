"""Graph-aware recovery advice: do it now while possible, else the stored fix."""

from sousvision.graph import Step, StepGraph
from sousvision.recovery import suggest, template_suggestion
from sousvision.tracker import Event, EventType


def pasta() -> StepGraph:
    steps = [Step(1, "Salt the water", if_skipped="The pasta tastes flat.",
                  fix="stir a pinch of salt into the sauce.", fixable_until=3),
             Step(2, "Add the spaghetti"), Step(3, "Drain the pasta"), Step(4, "Add the sauce")]
    return StepGraph("pasta", steps, [(1, 2), (2, 3), (3, 4)])


def test_skip_still_fixable_says_do_it_now_with_reason():
    e = Event(EventType.SKIPPED, 10.0, 2, related=[1])
    s = template_suggestion(e, pasta(), done_steps=[])
    assert s.startswith("Pause and do Salt the water now")
    assert "the pasta tastes flat" in s


def test_skip_past_its_deadline_gives_the_workaround():
    e = Event(EventType.SKIPPED, 60.0, 4, related=[1])
    s = template_suggestion(e, pasta(), done_steps=[2, 3])
    assert "too late" in s and "pinch of salt into the sauce" in s
    assert "Pause" not in s


def test_omitted_uses_fix_and_old_recipes_still_work():
    assert "pinch of salt" in suggest(Event(EventType.OMITTED, 90.0, 1), pasta(), [2, 3, 4],
                                      use_llm=False)
    plain = StepGraph.linear("p", ["A", "B"])
    s = suggest(Event(EventType.SKIPPED, 5.0, 2, related=[1]), plain, [], use_llm=False)
    assert s == "Pause and do A now, then continue with B."


def test_recovery_fields_round_trip_through_json():
    g = StepGraph.from_dict(pasta().to_dict())
    assert g.step(1).fixable_until == 3 and g.step(1).fix.startswith("stir")
