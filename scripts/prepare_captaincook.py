"""Prepare CaptainCook4D for SousVision: recipes, 1 fps VideoCLIP rows, SigLIP embeddings.

    python scripts/prepare_captaincook.py --root <GTG2Vid>/Dataset/CaptainCook4D \
        --official data/CaptainCook4D/official --features videoclip siglip
    -> recipes/captaincook/<task>.json
    -> artifacts/embeddings/videoclip/captaincook_<task>/<vid>.npy     (n_1fps, 256) float32
    -> artifacts/embeddings/siglip-base/captaincook_<task>/<vid>.npy   (n_1fps, 768) float16

Row i of every output is second i: the 10 fps row / frame round(i * 10), so it lines
up with `CaptainCook4D.annotations[vid].frame_actions(1.0)`. The official annotations
are github.com/CaptainCook4D/annotations (MIT); only annotation_json/error_annotations.json
is needed (for Order and Missing Step errors).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sousvision.captaincook import CAPTAINCOOK_TASKS, CaptainCook4D  # noqa: E402
from sousvision.features import subsample  # noqa: E402


def write_recipe(ds: CaptainCook4D, out_dir: Path) -> None:
    g = ds.task_graph()
    g.validate()
    out_dir.mkdir(parents=True, exist_ok=True)
    g.save(out_dir / f"{ds.task}.json")
    print(f"{ds.task}: {len(g.ids)} steps, {len(g.edges)} edges -> {out_dir / (ds.task + '.json')}")


def export_videoclip(ds: CaptainCook4D, vid: str, out: Path) -> None:
    src = ds.videoclip_file(vid)
    if src is None:
        print(f"  {vid}: no VideoCLIP file, skipping")
        return
    x = np.load(src, mmap_mode="r")
    n10 = len(ds.annotations[vid].actions10)
    if len(x) != n10:
        raise ValueError(f"{vid}: {len(x)} VideoCLIP rows, labels have {n10}")
    np.save(out / f"{vid}.npy", np.ascontiguousarray(subsample(x, 1.0, 10.0)).astype(np.float32))


def _open_rgb(path: Path, tries: int = 5) -> Image.Image:
    """Open and fully load one frame. On this Windows drive a read sometimes fails
    with EINVAL for a file that opens fine a moment later, so retry a few times."""
    for k in range(tries):
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(0.5 * (k + 1))
    raise AssertionError


def load_frames(ds: CaptainCook4D, vid: str, resize: int) -> list[Image.Image]:
    files = sorted(ds.frames_dir(vid).glob("*.jpg")) or sorted(ds.frames_dir(vid).glob("*.png"))
    n10 = len(ds.annotations[vid].actions10)
    if len(files) != n10:
        raise ValueError(f"{vid}: {len(files)} frames, labels have {n10}")
    out = []
    for f in files[::10]:
        im = _open_rgb(f)
        s = resize / min(im.size)
        out.append(im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--official", default=str(REPO / "data/CaptainCook4D/official"))
    ap.add_argument("--tasks", nargs="+", default=CAPTAINCOOK_TASKS)
    ap.add_argument("--features", nargs="*", default=["videoclip", "siglip"],
                    choices=["videoclip", "siglip"])
    ap.add_argument("--emb-root", default=str(REPO / "artifacts/embeddings"))
    ap.add_argument("--recipes", default=str(REPO / "recipes/captaincook"))
    ap.add_argument("--resize", type=int, default=384, help="shorter side before SigLIP")
    args = ap.parse_args()

    enc = None
    for task in args.tasks:
        ds = CaptainCook4D(args.root, task, args.official if Path(args.official).exists() else None)
        write_recipe(ds, Path(args.recipes))
        vids = ds.split("training") + ds.split("test")
        if "videoclip" in args.features:
            out = Path(args.emb_root) / "videoclip" / f"captaincook_{task}"
            out.mkdir(parents=True, exist_ok=True)
            for vid in vids:
                export_videoclip(ds, vid, out)
            print(f"{task}: VideoCLIP 1 fps -> {out}")
        if "siglip" in args.features:
            if enc is None:
                from sousvision.factory import build_encoder
                enc = build_encoder("siglip")
            out = Path(args.emb_root) / "siglip-base" / f"captaincook_{task}"
            out.mkdir(parents=True, exist_ok=True)
            for k, vid in enumerate(vids):
                dst = out / f"{vid}.npy"
                if dst.exists():
                    continue
                frames = load_frames(ds, vid, args.resize)
                np.save(dst, enc.embed_images(frames).astype(np.float16))
                print(f"  [{k + 1}/{len(vids)}] {task} {vid}: {len(frames)} frames")


if __name__ == "__main__":
    main()
