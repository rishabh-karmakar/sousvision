"""scripts/tune.py helpers: injected errors and the pooled probability cache (no data needed)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import tune  # noqa: E402
from sousvision.classifier import ClassifierScorer  # noqa: E402
from sousvision.egoper.data import Segment, VideoAnnotation  # noqa: E402

from helpers import chain_graph  # noqa: E402


def video(steps=(0, 1, 2, 3, 0), per=4, d=8, seed=0):
    rng = np.random.default_rng(seed)
    centres = {s: rng.normal(size=d) for s in set(steps)}
    embs = np.stack([centres[s] + 0.2 * rng.normal(size=d) for s in steps for _ in range(per)])
    segs = [Segment(float(i * per), float((i + 1) * per), s, 0) for i, s in enumerate(steps)]
    return embs.astype(np.float32), VideoAnnotation("v", segs)


def test_variants_inject_one_omission_and_one_repeat():
    g = chain_graph(3)
    embs, ann = video()
    out = {vid.split("__")[1]: (e, a) for vid, e, a in
           tune.make_variants("v", embs, ann, g, np.random.default_rng(0))}
    assert len(out) == 3 and "normal" in out
    omit = next(k for k in out if k.startswith("omit"))
    s = int(omit[4:])
    e, a = out[omit]
    assert s in (1, 2) and s not in a.observed_steps()  # step 3 has no dependents to reveal it
    assert len(e) == len(embs) - 4
    rep = next(k for k in out if k.startswith("rep"))
    e, a = out[rep]
    errs = [x for x in a.segments if x.is_error]
    assert len(e) == len(embs) + 4 and len(errs) == 1 and errs[0].action == int(rep[3:])


def test_pooled_memo_matches_the_live_classifier():
    embs, ann = video()
    y = ann.frame_actions(1.0)
    clf = ClassifierScorer.fit([0, 1, 2, 3], [embs], [y], window=3, with_anomaly=False)
    memo = tune.PooledMemo(clf, [("v", embs, ann)])
    for seq in (embs, embs[5:]):  # a cached video, then an unseen one (cache misses)
        clf.reset()
        memo.reset()
        live = np.stack([clf.probs(x) for x in seq])
        cached = np.stack([memo.probs(x) for x in seq])
        assert np.allclose(live, cached, atol=1e-6)
