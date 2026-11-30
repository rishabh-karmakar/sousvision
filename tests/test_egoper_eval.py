"""End to end on synthetic EgoPER style data: loader -> prototypes -> pipeline -> metrics."""

import numpy as np
import pytest

from sousvision.egoper.data import EgoPER
from sousvision.egoper.evaluate import EvalConfig, evaluate
from sousvision.egoper.synthetic import make_dataset
from sousvision.scorer import PrototypeScorer

from helpers import RULES


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("egoper")
    make_dataset(d / "data", d / "emb", task="quesadilla")
    ds = EgoPER(d / "data", "quesadilla")
    graph = ds.task_graph()
    xs, ys = [], []
    for vid in ds.split("training"):
        e = np.load(d / "emb" / f"{vid}.npy").astype(np.float32)
        a = ds.annotations[vid]
        lab, err = a.frame_actions(1.0), a.frame_errors(1.0)
        n = min(len(e), len(lab))
        xs.append(e[:n][~err[:n]]); ys.append(lab[:n][~err[:n]])
    scorer = PrototypeScorer.fit([0] + graph.ids, np.concatenate(xs), np.concatenate(ys))
    return ds, scorer, d / "emb"


def test_loader(synth):
    ds, _, _ = synth
    assert len(ds.split("training")) == 8 and len(ds.split("test")) == 8
    g = ds.task_graph()
    assert g.ids == list(range(1, 9)) and g.step(1).name == "Step 1"


def test_full_system_beats_ablations(synth):
    ds, scorer, emb = synth
    # pinned rule settings: the slower tuned EMA shifts segment edges, which moves
    # EDA on these short synthetic segments without changing any alert
    full = evaluate(ds, scorer, emb, "test", EvalConfig(), RULES)
    no_graph = evaluate(ds, scorer, emb, "test", EvalConfig(use_graph=False), RULES)
    assert full["live"]["step_frame_acc"] > 0.8
    assert full["egoper"]["omission_acc"] == 1.0
    assert full["egoper"]["micro_AUC"] > 0.7
    assert full["egoper"]["EDA"] >= no_graph["egoper"]["EDA"]
    assert full["live"]["alert_recall"] > no_graph["live"]["alert_recall"]
    assert full["live"]["decide_ms_p95"] < 50


def test_prototype_roundtrip(synth, tmp_path):
    _, scorer, _ = synth
    scorer.save(tmp_path / "p.npz")
    s2 = PrototypeScorer.load(tmp_path / "p.npz")
    x = np.ones(64) / 8
    assert np.allclose(scorer.probs(x), s2.probs(x))
