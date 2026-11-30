import pytest

from sousvision.egoper.task_graphs import EGOPER_TASKS, TASK_GRAPHS, step_edges, step_ids
from sousvision.graph import Step, StepGraph

from helpers import chain_graph


def test_chain_basics():
    g = chain_graph(4)
    assert g.topological_order() == [1, 2, 3, 4]
    assert g.ancestors(4) == {1, 2, 3}
    assert g.descendants(1) == {2, 3, 4}
    assert g.is_valid_order([1, 2, 3, 4]) and not g.is_valid_order([2, 1, 3, 4])


def test_cycle_rejected():
    with pytest.raises(ValueError):
        StepGraph("bad", [Step(1, "a"), Step(2, "b")], [(1, 2), (2, 1)])


def test_unknown_edge_rejected():
    with pytest.raises(ValueError):
        StepGraph("bad", [Step(1, "a")], [(1, 9)])


def test_parallel_branches_have_many_orders():
    g = StepGraph("par", [Step(i, str(i)) for i in range(1, 5)], [(1, 3), (2, 3), (3, 4)])
    orders = g.all_topological_orders()
    assert sorted(orders) == [[1, 2, 3, 4], [2, 1, 3, 4]]


def test_roundtrip(tmp_path):
    g = chain_graph(3, repeatable=(2,))
    g.save(tmp_path / "g.json")
    h = StepGraph.load(tmp_path / "g.json")
    assert h.edges == g.edges and h.step(2).repeatable


@pytest.mark.parametrize("task", EGOPER_TASKS)
def test_egoper_graphs_are_dags_over_all_steps(task):
    ids = step_ids(task)
    g = StepGraph(task, [Step(i, str(i)) for i in ids], step_edges(task))
    used = {n for e in TASK_GRAPHS[task]["edges"] for n in e}
    assert used == set(range(TASK_GRAPHS[task]["N"]))  # every node appears in some edge
    assert len(g.topological_order()) == len(ids)


def test_from_groups_any_order_inside_a_group():
    from sousvision.graph import Step, StepGraph
    g = StepGraph.from_groups("g", [[Step(0, "a")], [Step(0, "b"), Step(0, "c")], [Step(0, "d")]])
    assert g.ids == [1, 2, 3, 4]
    assert sorted(g.edges) == [(1, 2), (1, 3), (2, 4), (3, 4)]
    assert g.any_order_flags() == [False, False, True, False]
    assert g.is_valid_order([1, 3, 2, 4])
