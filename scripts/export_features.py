"""Write 1 fps feature folders from EgoPER's 10 fps I3D / VideoCLIP features.

Row i of the output is source row round(i * 10), which lines up with the SigLIP
cache and `ann.frame_actions(1.0)`. With --root and --task the source row count
is checked against the annotation (n_frames at 10 fps) for every video.

    python scripts/export_features.py --root data/EgoPER --task tea \
        --src ../Tea/tea_videoclip_timesformer_256/vc_v_features_10fps \
        --out artifacts/embeddings/videoclip/tea
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.features import export_folder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of <vid>.npy at --src-fps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--src-fps", type=float, default=10.0)
    ap.add_argument("--root", help="EgoPER root, to check lengths against annotation.json")
    ap.add_argument("--task")
    args = ap.parse_args()

    n_frames = None
    if args.root:
        from sousvision.egoper.data import EgoPER
        anns = EgoPER(args.root, args.task).annotations

        def n_frames(v):
            return anns[v].n_frames(args.src_fps) if v in anns else None

    written = export_folder(args.src, args.out, args.fps, args.src_fps, n_frames)
    print(f"wrote {len(written)} videos to {args.out}"
          + (" (lengths match annotation.json)" if n_frames else ""))


if __name__ == "__main__":
    main()
