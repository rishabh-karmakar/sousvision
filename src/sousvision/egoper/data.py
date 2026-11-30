"""EgoPER dataset access.

Expected layout (same as the official repo, root is configurable):

    <root>/annotation.json
    <root>/<task>/training.txt | validation.txt | test.txt
    <root>/<task>/frames_10fps/<video_id>/000001.png ...   (from preprocessing)
    <root>/<task>/trim_videos/<video_id>.mp4               (optional)

annotation.json, per task:
    segments[i].video_id
    segments[i].labels.time_stamp        [[start_s, end_s], ...]
    segments[i].labels.action            step id per segment, 0 = background
    segments[i].labels.action_type       0 = normal, >0 = an error type
    segments[i].labels.error_description free text per segment
    action2idx, actiontype2idx
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from ..graph import Step, StepGraph
from .task_graphs import TASK_GRAPHS, step_edges, step_ids


@dataclass
class Segment:
    start: float  # seconds
    end: float
    action: int
    action_type: int
    description: str = ""

    @property
    def is_error(self) -> bool:
        return self.action_type > 0


@dataclass
class VideoAnnotation:
    video_id: str
    segments: list[Segment]

    @property
    def duration(self) -> float:
        return max(s.end for s in self.segments)

    def n_frames(self, fps: float) -> int:
        return int(self.duration * fps)

    def frame_actions(self, fps: float) -> np.ndarray:
        out = np.zeros(self.n_frames(fps), dtype=np.int64)
        for s in self.segments:
            out[int(s.start * fps): int(s.end * fps)] = s.action
        return out

    def frame_errors(self, fps: float) -> np.ndarray:
        out = np.zeros(self.n_frames(fps), dtype=bool)
        for s in self.segments:
            if s.is_error:
                out[int(s.start * fps): int(s.end * fps)] = True
        return out

    def observed_steps(self) -> set[int]:
        return {s.action for s in self.segments if s.action > 0}


class EgoPER:
    def __init__(self, root: str | Path, task: str):
        if task not in TASK_GRAPHS:
            raise ValueError(f"unknown EgoPER task {task!r}")
        self.root = Path(root)
        self.task = task

    @cached_property
    def _raw(self) -> dict:
        with open(self.root / "annotation.json") as f:
            return json.load(f)[self.task]

    @cached_property
    def action2idx(self) -> dict[str, int]:
        return {k: int(v) for k, v in self._raw["action2idx"].items()}

    @cached_property
    def idx2action(self) -> dict[int, str]:
        return {v: k for k, v in self.action2idx.items()}

    @cached_property
    def actiontype2idx(self) -> dict[str, int]:
        return {k: int(v) for k, v in self._raw.get("actiontype2idx", {}).items()}

    @cached_property
    def annotations(self) -> dict[str, VideoAnnotation]:
        out = {}
        for seg in self._raw["segments"]:
            lab = seg["labels"]
            descs = lab.get("error_description") or [""] * len(lab["action"])
            segs = [
                Segment(float(ts[0]), float(ts[1]), int(a), int(t), str(d or ""))
                for ts, a, t, d in zip(lab["time_stamp"], lab["action"], lab["action_type"], descs)
            ]
            out[seg["video_id"]] = VideoAnnotation(seg["video_id"], segs)
        return out

    def split(self, name: str) -> list[str]:
        """name: training | validation | test"""
        path = self.root / self.task / f"{name}.txt"
        ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        return [i for i in ids if i in self.annotations]

    def frames_dir(self, video_id: str) -> Path:
        return self.root / self.task / "frames_10fps" / video_id

    def gt_omitted(self, video_id: str) -> set[int]:
        """Steps in the task graph never performed in the video (EgoPER definition)."""
        return set(step_ids(self.task)) - self.annotations[video_id].observed_steps()

    def task_graph(self) -> StepGraph:
        steps = []
        for sid in step_ids(self.task):
            raw = self.idx2action.get(sid, f"step {sid}")
            steps.append(Step(id=sid, name=_pretty(raw), description=_pretty(raw)))
        return StepGraph(name=f"egoper_{self.task}", steps=steps, edges=step_edges(self.task),
                         source="egoper")


def _pretty(action_name: str) -> str:
    s = re.sub(r"[_\-]+", " ", action_name).strip()
    return s[:1].upper() + s[1:] if s else s
