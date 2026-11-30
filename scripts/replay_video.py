"""Run a recorded video through the live pipeline and print alerts next to ground truth.

Same code path as the web app (SousVision.process_image at 1 fps of video time).

    python scripts/replay_video.py --video data/EgoPER/tea/trim_videos/tea_u1_a2_error_004.mp4 \
        --recipe egoper/tea --scorer hybrid
    # add --realtime to pace it like a live session
    # tracker settings: --tracker-config results/tuned_tea.json, any TrackerConfig
    # field as a flag (--enter-threshold 0.3), or SOUSVISION_* env vars
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sousvision.factory import build_encoder, build_scorer  # noqa: E402
from sousvision.graph import StepGraph  # noqa: E402
from sousvision.pipeline import SousVision  # noqa: E402
from sousvision.tracker import TrackerConfig  # noqa: E402


def frames(path: Path, fps: float):
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    every = max(int(round(src_fps / fps)), 1)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield i / src_fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1


def fmt(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--recipe", default="egoper/tea", help="key under recipes/ or a JSON path")
    ap.add_argument("--scorer", default="hybrid", choices=["text", "proto", "hybrid"])
    ap.add_argument("--prototypes", default=None, help="default artifacts/prototypes/<task>.npz")
    ap.add_argument("--egoper-root", default=str(ROOT / "data/EgoPER"))
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--text-temperature", type=float, default=None)
    ap.add_argument("--proto-temperature", type=float, default=None)
    TrackerConfig.add_cli_args(ap)
    args = ap.parse_args()

    rpath = Path(args.recipe) if args.recipe.endswith(".json") else ROOT / "recipes" / f"{args.recipe}.json"
    graph = StepGraph.load(rpath)
    proto = args.prototypes or ROOT / "artifacts/prototypes" / f"{graph.name.removeprefix('egoper_')}.npz"
    kind = args.scorer if args.scorer == "text" or Path(proto).exists() else "text"
    if kind != args.scorer:
        print(f"no prototypes at {proto}, using the text scorer")
    enc = build_encoder("siglip")
    if args.tracker_config:  # also carries the tuned temperatures
        os.environ["SOUSVISION_TRACKER_CONFIG"] = args.tracker_config
    scorer = build_scorer(kind, graph, enc, proto, args.text_temperature, args.proto_temperature)
    sv = SousVision(graph, scorer, encoder=enc, tracker_cfg=TrackerConfig.from_args(args, scorer=kind))

    video = Path(args.video)
    t_end, t0 = 0.0, time.monotonic()
    print(f"replaying {video.name} with {kind} scorer on {graph.name}\n")
    for t, img in frames(video, args.fps):
        if args.realtime:
            time.sleep(max(0.0, t - (time.monotonic() - t0)))
        r = sv.process_image(img, t)
        for e in r.events:
            tag = "ALERT" if e.is_error else "     "
            print(f"{tag} {fmt(t)}  {e.message}")
        t_end = t
    for e in sv.finalize(t_end):
        print(f"ALERT {fmt(t_end)}  {e.message}")

    root = Path(args.egoper_root)
    if (root / "annotation.json").exists():
        from sousvision.egoper.data import EgoPER
        task = video.stem.split("_")[0]
        try:
            ds = EgoPER(root, task)
            ann = ds.annotations[video.stem]
        except (ValueError, KeyError):
            return
        types = {v: k.removeprefix("Error_") for k, v in ds.actiontype2idx.items()}
        print("\nground truth:")
        for s in ann.segments:
            if s.is_error:
                print(f"  {fmt(s.start)}-{fmt(s.end)}  {types.get(s.action_type)}: {s.description}")
        for i in sorted(ds.gt_omitted(video.stem)):
            print(f"  omitted: {ds.idx2action.get(i)}")
        if not any(s.is_error for s in ann.segments) and not ds.gt_omitted(video.stem):
            print("  no errors")


if __name__ == "__main__":
    main()
