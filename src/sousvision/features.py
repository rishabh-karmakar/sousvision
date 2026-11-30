"""Frame feature folders at 1 fps, and feature sets built from them.

EgoPER ships I3D (2048-d) and VideoCLIP (256-d, Ego4D-pretrained TimeSformer)
features at 10 fps, one row per 10 fps frame, so row j covers time j / 10 s and
the row count equals `Annotation.n_frames(10)`. SousVision runs at 1 fps, and its
SigLIP cache keeps frame round(t * 10) of the 10 fps frames for t = 0, 1, 2, ...
`subsample` takes the same rows, so row i of every folder lines up with SigLIP
row i and with `ann.frame_actions(1.0)`.

A feature set is one folder or several joined with "+"; parts are L2-normalised
before concatenation so each contributes equally whatever its scale or width.

    python scripts/export_features.py --src <dir of 10 fps .npy> --out artifacts/embeddings/i3d/tea
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def subsample(x: np.ndarray, fps: float = 1.0, src_fps: float = 10.0) -> np.ndarray:
    """Rows round(t * src_fps) for t = 0, 1/fps, 2/fps, ... that exist in `x`."""
    n_out = math.ceil(len(x) * fps / src_fps)
    idx = np.round(np.arange(n_out) * src_fps / fps).astype(int)
    return np.asarray(x)[idx[idx < len(x)]]


def export_folder(src: str | Path, out: str | Path, fps: float = 1.0,
                  src_fps: float = 10.0, n_frames=None) -> dict[str, tuple[int, int]]:
    """Subsample every <vid>.npy in `src` into `out`, keeping the dtype.

    `n_frames(vid) -> int | None` gives the expected source row count (for EgoPER,
    `ann.n_frames(src_fps)`); a mismatch raises, since it would shift every label.
    Returns {vid: (source rows, written rows)}.
    """
    src, out = Path(src), Path(out)
    files = sorted(src.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"no .npy files in {src}")
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for f in files:
        x = np.load(f, mmap_mode="r")
        want = n_frames(f.stem) if n_frames is not None else None
        if want is not None and len(x) != want:
            raise ValueError(f"{f.stem}: {len(x)} rows at {src_fps} fps, annotation expects {want}")
        y = np.ascontiguousarray(subsample(x, fps, src_fps))
        np.save(out / f.name, y)
        written[f.stem] = (len(x), len(y))
    return written


def parse_feature_set(spec: str) -> list[Path]:
    """"a+b" -> [Path(a), Path(b)]."""
    return [Path(p) for p in spec.split("+") if p]


def available(dirs: list[Path], vids: list[str]) -> list[str]:
    """Videos (in the given order) that have a file in every folder."""
    return [v for v in vids if all((d / f"{v}.npy").exists() for d in dirs)]


def _l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def load_features(dirs: list[Path], vid: str) -> np.ndarray:
    """One video's features from one folder (as stored, float32) or several
    (each part L2-normalised, cut to the shortest, concatenated)."""
    parts = [np.load(d / f"{vid}.npy").astype(np.float32) for d in dirs]
    if len(parts) == 1:
        return parts[0]
    n = min(len(p) for p in parts)
    return np.concatenate([_l2n(p[:n]) for p in parts], axis=1)
