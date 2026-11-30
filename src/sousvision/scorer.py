"""Turn a frame embedding into step probabilities.

* TextScorer: zero shot. Cosine similarity between the frame and text prompts
  for each step (plus background prompts). Works for any recipe.
* PrototypeScorer: few shot, in the spirit of EgoPED's step prototypes. Each
  step keeps k prototype embeddings built from normal training frames. Gives
  better step recognition on a known recipe and an anomaly score (distance from
  the prototypes), which catches slips and modifications the graph cannot see.
* HybridScorer: weighted mix of the two.

All scorers return probabilities over labels = [0 (background), *step_ids].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .graph import StepGraph

STEP_TEMPLATES = [
    "a first person photo of hands {}",
    "egocentric view of someone in a kitchen: {}",
    "{}",
]
BACKGROUND_PROMPTS = [
    "a first person photo of an empty kitchen counter",
    "egocentric view of someone looking around the kitchen, not cooking",
    "a blurry photo of a kitchen",
]


def softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    z = x / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


class Scorer(Protocol):
    labels: list[int]

    def probs(self, emb: np.ndarray) -> np.ndarray: ...

    def anomaly(self, emb: np.ndarray, label: int) -> float | None: ...


class TextScorer:
    def __init__(self, labels: list[int], label_embs: np.ndarray, temperature: float = 0.03):
        self.labels = labels
        self.label_embs = l2n(label_embs)
        self.temperature = temperature

    @classmethod
    def from_graph(cls, graph: StepGraph, encoder, temperature: float = 0.03) -> "TextScorer":
        embs = [l2n(encoder.embed_texts(BACKGROUND_PROMPTS)).mean(0)]
        for s in graph.steps:
            prompts = [t.format(s.prompt_text().rstrip(".").lower()) for t in STEP_TEMPLATES]
            embs.append(l2n(encoder.embed_texts(prompts)).mean(0))
        return cls([0] + graph.ids, np.stack(embs), temperature)

    def similarities(self, emb: np.ndarray) -> np.ndarray:
        return self.label_embs @ l2n(emb)

    def probs(self, emb: np.ndarray) -> np.ndarray:
        return softmax(self.similarities(emb), self.temperature)

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        return None


@dataclass
class PrototypeStats:
    mean: float
    std: float
    # set by scripts/calibrate_anomaly.py from held out normal frames: the z score at
    # the calibration quantile for this step, and the slope of the logistic. With
    # them, anomaly 0.5 means "as unusual as that quantile of normal frames".
    z_cal: float | None = None
    slope: float = 1.0


class PrototypeScorer:
    """protos[label] is (k, d); stats[label] holds the distance distribution on train frames."""

    def __init__(self, labels: list[int], protos: dict[int, np.ndarray],
                 stats: dict[int, PrototypeStats], temperature: float = 0.03):
        self.labels = labels
        self.protos = {k: l2n(v) for k, v in protos.items()}
        self.stats = stats
        self.temperature = temperature

    def _max_sim(self, emb: np.ndarray, label: int) -> float:
        p = self.protos.get(label)
        return -1.0 if p is None else float((p @ emb).max())

    def probs(self, emb: np.ndarray) -> np.ndarray:
        e = l2n(emb)
        sims = np.array([self._max_sim(e, lab) for lab in self.labels])
        return softmax(sims, self.temperature)

    def z_score(self, emb: np.ndarray, label: int) -> float | None:
        """Distance to the step's nearest prototype, in std units of its training frames."""
        if label not in self.protos or label not in self.stats:
            return None
        d = 1.0 - self._max_sim(l2n(emb), label)
        st = self.stats[label]
        return float((d - st.mean) / max(st.std, 1e-4))

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        z = self.z_score(emb, label)
        if z is None:
            return None
        st = self.stats[label]
        z_cal = getattr(st, "z_cal", None)  # files saved before calibration lack it
        if z_cal is None:
            return float(1.0 / (1.0 + np.exp(-(z - 2.0))))  # ~0.5 at two std above normal
        return float(1.0 / (1.0 + np.exp(-getattr(st, "slope", 1.0) * (z - z_cal))))

    # -------- build and io --------
    @classmethod
    def fit(cls, labels: list[int], embs: np.ndarray, frame_labels: np.ndarray,
            k: int = 2, temperature: float = 0.03, seed: int = 0) -> "PrototypeScorer":
        """embs: (n, d) from NORMAL (non error) frames, frame_labels: (n,) label ids."""
        from sklearn.cluster import KMeans

        embs = l2n(embs)
        protos, stats = {}, {}
        for lab in labels:
            x = embs[frame_labels == lab]
            if len(x) == 0:
                continue
            kk = min(k, len(x))
            centers = KMeans(n_clusters=kk, n_init=5, random_state=seed).fit(x).cluster_centers_
            centers = l2n(centers)
            d = 1.0 - (x @ centers.T).max(axis=1)
            protos[lab] = centers
            stats[lab] = PrototypeStats(float(d.mean()), float(d.std() + 1e-4))
        return cls(labels, protos, stats, temperature)

    def save(self, path: str | Path) -> None:
        np.savez(path, labels=np.array(self.labels),
                 **{f"proto_{k}": v for k, v in self.protos.items()},
                 **{f"stat_{k}": np.array([s.mean, s.std] + (
                     [] if getattr(s, "z_cal", None) is None else [s.z_cal, s.slope]))
                    for k, s in self.stats.items()},
                 temperature=np.array(self.temperature))

    @classmethod
    def load(cls, path: str | Path) -> "PrototypeScorer":
        z = np.load(path)
        protos = {int(k[6:]): z[k] for k in z.files if k.startswith("proto_")}
        stats = {int(k[5:]): PrototypeStats(*z[k].tolist()) for k in z.files if k.startswith("stat_")}
        return cls(z["labels"].tolist(), protos, stats, float(z["temperature"]))


class HybridScorer:
    def __init__(self, text: TextScorer, proto: PrototypeScorer, w_text: float = 0.3):
        assert text.labels == proto.labels, "scorers must share the label order"
        self.labels = text.labels
        self.text, self.proto, self.w_text = text, proto, w_text

    def probs(self, emb: np.ndarray) -> np.ndarray:
        return self.w_text * self.text.probs(emb) + (1 - self.w_text) * self.proto.probs(emb)

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        return self.proto.anomaly(emb, label)


class ScriptedScorer:
    """No model. Walks through the recipe on a timer and skips one step, so the
    UI, alerts and voice can be developed and rehearsed without a GPU."""

    def __init__(self, graph: StepGraph, seconds_per_step: float = 6.0, skip_index: int = 2):
        self.labels = [0] + graph.ids
        order = graph.topological_order()
        if 0 <= skip_index < len(order) - 1:
            order = order[:skip_index] + order[skip_index + 1:]
        self.order = order
        self.seconds_per_step = seconds_per_step
        self.t0: float | None = None

    def probs_at(self, t: float) -> np.ndarray:
        if self.t0 is None:
            self.t0 = t
        i = int((t - self.t0) // self.seconds_per_step)
        p = np.full(len(self.labels), 0.02)
        lab = self.order[i] if i < len(self.order) else 0
        p[self.labels.index(lab)] = 0.9
        return p / p.sum()

    def probs(self, emb: np.ndarray) -> np.ndarray:  # pragma: no cover - use probs_at
        raise NotImplementedError

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        return None


class OracleScorer:
    """Upper bound: the 'embedding' is already a one hot row over the labels.

    Feed it ground truth step sequences (optionally corrupted) to measure how
    well the tracker and graph rules do when recognition is perfect, with
    `egoper.evaluate.run_video` unchanged.
    """

    def __init__(self, graph: StepGraph):
        self.labels = [0] + graph.ids

    def probs(self, emb: np.ndarray) -> np.ndarray:
        return np.asarray(emb, dtype=float)

    def anomaly(self, emb: np.ndarray, label: int) -> float | None:
        return None
