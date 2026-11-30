"""Step classifier on frozen frame embeddings, with causal temporal pooling.

Nearest-prototype matching on single SigLIP frames gets only 23 to 31% step
accuracy on EgoPER tea: one frame of "hands near a mug" is ambiguous. Two
cheap fixes, both causal so they work live:

* pool: average the embedding over the last `window` ticks (seconds at 1 fps);
* classifier: multinomial logistic regression trained on frames of normal
  videos, instead of distance to k-means prototypes.

`ClassifierScorer` follows the Scorer protocol (labels, probs, anomaly). It keeps
the pooling buffer, so call `reset()` between videos; `SousVision` does this.
The anomaly score comes from an optional `PrototypeScorer` fit on the same frames.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from .scorer import PrototypeScorer, l2n


def causal_pool(embs: np.ndarray, window: int) -> np.ndarray:
    """Row t = mean of rows max(0, t - window + 1) .. t, re-normalised."""
    if window <= 1:
        return l2n(embs.astype(np.float32))
    x = l2n(embs.astype(np.float32))
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1]), np.float32), x]), axis=0)
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - window, 0)
    return l2n((c[idx] - c[lo]) / (idx - lo)[:, None])


class ClassifierScorer:
    def __init__(self, labels: list[int], clf, window: int = 1,
                 proto: PrototypeScorer | None = None):
        self.labels = list(labels)
        self.clf = clf
        self.window = window
        self.proto = proto
        # predict_proba columns follow clf.classes_; map them to our label order
        cols = {int(c): i for i, c in enumerate(clf.classes_)}
        self._cols = [cols.get(lab) for lab in self.labels]
        self._buf: deque[np.ndarray] = deque(maxlen=max(window, 1))

    def reset(self) -> None:
        self._buf.clear()

    def _pooled(self, emb: np.ndarray) -> np.ndarray:
        self._buf.append(l2n(np.asarray(emb, dtype=np.float32)))
        return l2n(np.mean(self._buf, axis=0))

    def probs(self, emb: np.ndarray) -> np.ndarray:
        p = self.clf.predict_proba(self._pooled(emb)[None])[0]
        out = np.array([p[c] if c is not None else 0.0 for c in self._cols])
        return out / max(out.sum(), 1e-8)

    def probs_batch(self, embs: np.ndarray) -> np.ndarray:
        """Offline: all frames of one video at once (same result as calling probs per frame)."""
        p = self.clf.predict_proba(causal_pool(embs, self.window))
        out = np.stack([p[:, c] if c is not None else np.zeros(len(p)) for c in self._cols], 1)
        return out / np.maximum(out.sum(1, keepdims=True), 1e-8)

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        return None if self.proto is None else self.proto.anomaly(emb, label)

    # -------- build and io --------
    @classmethod
    def fit(cls, labels: list[int], embs_per_video: list[np.ndarray],
            labels_per_video: list[np.ndarray], window: int = 5, C: float = 1.0,
            balanced: bool = True, with_anomaly: bool = True) -> "ClassifierScorer":
        """embs_per_video[i]: (n_i, d) frames of one video; labels_per_video[i]: (n_i,)
        label ids, with -1 for frames to leave out (errors, unknown actions).
        Pooling runs per video, so windows never cross video boundaries."""
        from sklearn.linear_model import LogisticRegression

        xs, ys, raw = [], [], []
        for e, y in zip(embs_per_video, labels_per_video):
            n = min(len(e), len(y))
            keep = np.isin(y[:n], labels)
            xs.append(causal_pool(e[:n], window)[keep])
            raw.append(l2n(e[:n].astype(np.float32))[keep])
            ys.append(y[:n][keep])
        x, y = np.concatenate(xs), np.concatenate(ys)
        clf = LogisticRegression(C=C, max_iter=2000,
                                 class_weight="balanced" if balanced else None)
        clf.fit(x, y)
        proto = PrototypeScorer.fit(labels, np.concatenate(raw), y) if with_anomaly else None
        return cls(labels, clf, window, proto)

    def save(self, path: str | Path) -> None:
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"labels": self.labels, "clf": self.clf, "window": self.window,
                     "proto": None if self.proto is None else
                     {"protos": self.proto.protos, "stats": self.proto.stats}}, path)

    @classmethod
    def load(cls, path: str | Path) -> "ClassifierScorer":
        import joblib
        d = joblib.load(path)
        proto = None
        if d["proto"] is not None:
            proto = PrototypeScorer(d["labels"], d["proto"]["protos"], d["proto"]["stats"])
        return cls(d["labels"], d["clf"], d["window"], proto)
