"""Cache SigLIP frame embeddings for EgoPER videos at a low frame rate.

Reads <root>/<task>/frames_10fps/<video_id>/*.png (official preprocessing) and
keeps every (10 / fps)-th frame. Falls back to decoding trim_videos/<id>.mp4
with OpenCV when frames were not extracted.

    python scripts/extract_embeddings.py --root data/EgoPER --task quesadilla --fps 1
    -> artifacts/embeddings/siglip-base/quesadilla/<video_id>.npy   (n_frames, d)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper.data import EgoPER  # noqa: E402
from sousvision.factory import build_encoder  # noqa: E402


def frames_from_dir(d: Path, fps: float) -> list[Image.Image]:
    files = sorted(d.glob("*.png")) or sorted(d.glob("*.jpg"))
    step = max(int(round(10 / fps)), 1)
    return [Image.open(f).convert("RGB") for f in files[::step]]


def frames_from_video(path: Path, fps: float) -> list[Image.Image]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    every = max(int(round(src_fps / fps)), 1)
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            out.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--splits", default="training,validation,test")
    ap.add_argument("--model", default=None)
    ap.add_argument("--lora", default=None, help="fine tuned adapter (milestone M4)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resize", type=int, default=384, help="shorter side before encoding")
    args = ap.parse_args()

    ds = EgoPER(args.root, args.task)
    tag = "siglip-lora" if args.lora else "siglip-base"
    out = Path(args.out or f"artifacts/embeddings/{tag}/{args.task}")
    out.mkdir(parents=True, exist_ok=True)
    enc = build_encoder("siglip", args.model, args.lora)

    vids = [v for s in args.splits.split(",") for v in ds.split(s)]
    for k, vid in enumerate(vids):
        dst = out / f"{vid}.npy"
        if dst.exists():
            continue
        d = ds.frames_dir(vid)
        if d.exists():
            frames = frames_from_dir(d, args.fps)
        else:
            frames = frames_from_video(ds.root / args.task / "trim_videos" / f"{vid}.mp4", args.fps)
        frames = [f.resize((args.resize * f.width // min(f.size), args.resize * f.height // min(f.size)))
                  for f in frames]
        np.save(dst, enc.embed_images(frames).astype(np.float16))
        print(f"[{k + 1}/{len(vids)}] {vid}: {len(frames)} frames")


if __name__ == "__main__":
    main()
