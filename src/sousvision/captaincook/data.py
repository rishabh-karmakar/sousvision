"""CaptainCook4D access with the same interface as `egoper.data.EgoPER`.

Layout (GTG2Vid's processed release, root is configurable):

    <root>/action2idx.json                                   {task: {name: id}}, BG = 0
    <root>/<task>/training.txt | test.txt                    video ids (no validation split)
    <root>/<task>/<task>_labels_10fps/**/<vid>.txt           one line per 10 fps frame:
                                                             action|type or action|type|description
    <root>/<task>/<task>_frames_10fps/<vid>_360p/*.jpg
    <root>/<task>/<task>_videoclip_timesformer_256/**/<vid>_360p.npy   (n_10fps, 256)

Official annotations (github.com/CaptainCook4D/annotations, MIT), optional:

    <official>/error_annotations.json    per recording, per step: start/end seconds and
                                         error tags (Preparation, Measurement, Order, Timing,
                                         Technique, Temperature, Missing Step, Other)

Two things the processed 10 fps labels lose, which is why the official file matters:

* Only one error category per step survives, and steps whose only error is an
  Order Error are labelled Normal. Missing Step has no frames at all.
* Steps that start at t = 0 are dropped (labelled BG). In cucumberraita this
  removes "whisk the curd" from 9 of 10 training videos.

`labels="gtg2vid"` (default) keeps GTG2Vid's frame labels for frame level
metrics (EDA, AUC, ED F1), so those are comparable with the published table,
and adds the official tags to each segment so alert matching and per category
recall see Order errors. `labels="official"` builds frames and segments from
the official step times instead (all categories are frame errors).

Omissions (`gt_omitted`) are the official Missing Step tags when available,
else graph steps absent from the frame labels.
"""

from __future__ import annotations

import difflib
import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from ..egoper.data import Segment, VideoAnnotation
from ..egoper.evaluate import error_intervals
from ..graph import Step, StepGraph
from .task_graphs import ACTIONTYPE2IDX, TASK_GRAPHS, pretty_step, step_edges, step_ids

SRC_FPS = 10.0
MISSING = "Missing Step"


@dataclass
class CCSegment(Segment):
    tags: tuple[str, ...] = ()  # every official error category on this step


@dataclass
class CCVideoAnnotation(VideoAnnotation):
    """Segments plus the 10 fps frame arrays they came from. Frame accessors
    take row round(t * 10) for t = 0, 1/fps, ..., the same rows as the 1 fps
    feature caches (`features.subsample`)."""

    actions10: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    errors10: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))

    @property
    def duration(self) -> float:
        return len(self.actions10) / SRC_FPS

    def _rows(self, fps: float) -> np.ndarray:
        n = math.ceil(len(self.actions10) * fps / SRC_FPS)
        idx = np.round(np.arange(n) * SRC_FPS / fps).astype(int)
        return idx[idx < len(self.actions10)]

    def n_frames(self, fps: float) -> int:
        return len(self._rows(fps))

    def frame_actions(self, fps: float) -> np.ndarray:
        return self.actions10[self._rows(fps)].copy()

    def frame_errors(self, fps: float) -> np.ndarray:
        return self.errors10[self._rows(fps)].copy()


def resolve_action(name: str, action2idx: dict[str, int]) -> int | None:
    """Action id for a step name. The label files spell a few names differently
    from action2idx ("chat masala" vs "chaat masala"), so fall back to the
    closest name when it is near enough to be unambiguous."""
    name = name.strip()
    if name in action2idx:
        return action2idx[name]
    hit = difflib.get_close_matches(name, list(action2idx), n=1, cutoff=0.9)
    return action2idx[hit[0]] if hit else None


def parse_label_lines(lines: list[str], action2idx: dict[str, int]) -> tuple[np.ndarray, list[str]]:
    """10 fps label lines -> (action ids, error category per frame, '' = normal)."""
    acts, errs = np.zeros(len(lines), np.int64), []
    cache: dict[str, int | None] = {}
    for i, line in enumerate(lines):
        parts = line.rstrip("\n").split("|")
        name = parts[0].strip()
        if name not in cache:
            cache[name] = resolve_action(name, action2idx)
        if cache[name] is None:
            raise ValueError(f"unknown action {name!r}")
        acts[i] = cache[name]
        typ = parts[1].strip() if len(parts) > 1 else "Normal"
        errs.append("" if typ == "Normal" else typ)
    return acts, errs


def runs(acts: np.ndarray, errs: list[str]) -> list[tuple[int, int, int, str]]:
    """Maximal runs of equal (action, error) -> (start row, end row, action, error)."""
    out, s = [], 0
    for i in range(1, len(acts) + 1):
        if i == len(acts) or acts[i] != acts[s] or errs[i] != errs[s]:
            out.append((s, i, int(acts[s]), errs[s]))
            s = i
    return out


def _primary(tags) -> int:
    """action_type for a tag set: first category in the official order (0 = normal)."""
    idx = [ACTIONTYPE2IDX[t] for t in tags if t in ACTIONTYPE2IDX and t != "Normal"]
    return min(idx) if idx else 0


class CaptainCook4D:
    def __init__(self, root: str | Path, task: str, official: str | Path | None = None,
                 labels: str = "gtg2vid"):
        if task not in TASK_GRAPHS:
            raise ValueError(f"unknown CaptainCook4D task {task!r} (have {sorted(TASK_GRAPHS)})")
        if labels not in ("gtg2vid", "official"):
            raise ValueError("labels must be 'gtg2vid' or 'official'")
        self.root = Path(root)
        self.task = task
        self.official = Path(official) if official else None
        self.labels = labels
        if labels == "official" and self.official is None:
            raise ValueError("labels='official' needs the official annotation folder")

    # ---------------------------------------------------------------- names
    @cached_property
    def action2idx(self) -> dict[str, int]:
        with open(self.root / "action2idx.json", encoding="utf-8") as f:
            return {k.strip(): int(v) for k, v in json.load(f)[self.task].items()}

    @cached_property
    def idx2action(self) -> dict[int, str]:
        return {v: k for k, v in self.action2idx.items()}

    @property
    def actiontype2idx(self) -> dict[str, int]:
        return {k: v for k, v in ACTIONTYPE2IDX.items() if v > 0}

    # ---------------------------------------------------------------- raw files
    def label_file(self, video_id: str) -> Path:
        hits = sorted((self.root / self.task).glob(f"{self.task}_labels_10fps/**/{video_id}.txt"))
        if not hits:
            raise FileNotFoundError(f"no 10 fps labels for {video_id}")
        return hits[0]

    def frames_dir(self, video_id: str) -> Path:
        return self.root / self.task / f"{self.task}_frames_10fps" / f"{video_id}_360p"

    def videoclip_file(self, video_id: str) -> Path | None:
        hits = sorted((self.root / self.task).glob(
            f"{self.task}_videoclip_timesformer_256/**/{video_id}_360p.npy"))
        return hits[0] if hits else None

    def _video_ids(self) -> list[str]:
        files = (self.root / self.task).glob(f"{self.task}_labels_10fps/**/*.txt")
        return sorted({f.stem for f in files})

    @cached_property
    def _official_steps(self) -> dict[str, list[dict]]:
        """recording id -> official steps with action id, times and tags."""
        if self.official is None:
            return {}
        with open(self.official / "error_annotations.json", encoding="utf-8") as f:
            raw = json.load(f)
        out = {}
        for rec in raw:
            rows = []
            for s in rec["step_annotations"]:
                act = resolve_action(s["description"], self.action2idx)
                if act is None:
                    continue  # another task's recording
                tags = tuple(dict.fromkeys(e["tag"] for e in (s.get("errors") or [])))
                rows.append({"action": act, "start": float(s["start_time"]),
                             "end": float(s["end_time"]), "tags": tags})
            if rows:
                out[rec["recording_id"]] = rows
        return out

    # ---------------------------------------------------------------- annotations
    @cached_property
    def annotations(self) -> dict[str, CCVideoAnnotation]:
        return {vid: self._load(vid) for vid in self._video_ids()}

    def _load(self, vid: str) -> CCVideoAnnotation:
        lines = [ln for ln in self.label_file(vid).read_text(encoding="utf-8").splitlines() if ln.strip()]
        acts, errs = parse_label_lines(lines, self.action2idx)
        steps = [s for s in self._official_steps.get(vid, []) if s["start"] >= 0]
        if self.labels == "official":
            return self._from_official(vid, len(acts), steps)
        segs = []
        for a, b, act, err in runs(acts, errs):
            t0, t1 = a / SRC_FPS, b / SRC_FPS
            tags: tuple[str, ...] = (err,) if err else ()
            if act > 0 and steps:
                best = max((s for s in steps if s["action"] == act),
                           key=lambda s: min(s["end"], t1) - max(s["start"], t0), default=None)
                if best is not None and min(best["end"], t1) > max(best["start"], t0):
                    tags = tuple(dict.fromkeys(tags + best["tags"]))
            tags = tuple(t for t in tags if t != MISSING)
            segs.append(CCSegment(t0, t1, act, _primary(tags), "", tags))
        return CCVideoAnnotation(vid, segs, acts, np.array([bool(e) for e in errs]))

    def _from_official(self, vid: str, n10: int, steps: list[dict]) -> CCVideoAnnotation:
        acts, errs = np.zeros(n10, np.int64), np.zeros(n10, bool)
        segs = []
        for s in sorted(steps, key=lambda s: s["start"]):
            tags = tuple(t for t in s["tags"] if t != MISSING)
            lo, hi = int(round(s["start"] * SRC_FPS)), min(int(round(s["end"] * SRC_FPS)), n10)
            acts[lo:hi] = s["action"]
            errs[lo:hi] = bool(tags)
            segs.append(CCSegment(s["start"], min(s["end"], n10 / SRC_FPS), s["action"],
                                  _primary(tags), "", tags))
        if not segs:
            segs = [CCSegment(0.0, n10 / SRC_FPS, 0, 0)]
        return CCVideoAnnotation(vid, segs, acts, errs)

    # ---------------------------------------------------------------- splits and graph
    def split(self, name: str) -> list[str]:
        """training | test. CaptainCook4D (GTG2Vid release) has no validation split."""
        path = self.root / self.task / f"{name}.txt"
        if not path.exists():
            return []
        ids = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
        return [i for i in ids if i in self.annotations]

    def gt_omitted(self, video_id: str) -> set[int]:
        rows = self._official_steps.get(video_id)
        if rows is not None:
            return {s["action"] for s in rows if MISSING in s["tags"]}
        return set(step_ids(self.task)) - self.annotations[video_id].observed_steps()

    def error_tags(self, video_id: str) -> dict[str, int]:
        """Official step level count per category (Missing Step included)."""
        out: dict[str, int] = {}
        for s in self._official_steps.get(video_id, []):
            for t in s["tags"]:
                out[t] = out.get(t, 0) + 1
        return out

    def task_graph(self) -> StepGraph:
        names = TASK_GRAPHS[self.task]["steps"]
        steps = [Step(id=sid, name=pretty_step(self.idx2action.get(sid, names[sid])),
                      description=pretty_step(names[sid])) for sid in step_ids(self.task)]
        return StepGraph(name=f"captaincook_{self.task}", steps=steps, edges=step_edges(self.task),
                         source="captaincook4d")


def tagged_intervals(ann: VideoAnnotation, graph: StepGraph,
                     omitted: set[int]) -> list[tuple[float, float, set[str]]]:
    """`evaluate.error_intervals` (same order) with every category each interval stands
    for: a step's official tags, plus Missing Step for the reveal interval of an omission."""
    tags: dict[tuple[float, float], set[str]] = {}
    for s in ann.segments:
        if s.is_error:
            tags.setdefault((s.start, s.end), set()).update(getattr(s, "tags", ()) or {"error"})
    for o in sorted(omitted):
        later = graph.descendants(o)
        reveal = next((seg for seg in ann.segments if seg.action in later), None)
        if reveal is not None:
            tags.setdefault((reveal.start, reveal.end), set()).add(MISSING)
    return [(a, b, tags[(a, b)]) for a, b in error_intervals(ann, graph, omitted)]
