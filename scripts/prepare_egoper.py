"""Arrange the EgoPER download into the layout our loader expects, without copying videos.

The OneDrive download arrives as separate folders (EgoPer/, Tea/, Pinwheel/, ...).
This script builds

    data/EgoPER/annotation.json, task_graph.txt
    data/EgoPER/<task>/trim_videos      -> link to the downloaded videos (if any)
    data/EgoPER/<task>/features_10fps   -> link to the extracted I3D features (if any)
    data/EgoPER/<task>/{training,validation,test}.txt   official splits, when shipped

Validation is not in the download; for a task with official training and test
lists, the normal videos in neither list become validation (EgoPED's protocol keeps
10% of normal videos for validation).

    python scripts/prepare_egoper.py --src .. --out data/EgoPER
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sousvision.egoper.task_graphs import EGOPER_TASKS, TASK_GRAPHS  # noqa: E402

# downloaded folder names per task (the download is inconsistent about them)
TASK_DIRS = {"coffee": ["Coffee"], "oatmeal": ["Oatmeal"], "pinwheels": ["Pinwheel", "Pinwheels"],
             "quesadilla": ["Quesadilla"], "tea": ["Tea"]}


def link_dir(dst: Path, src: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":  # a junction needs no admin rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src.resolve())],
                       check=True, capture_output=True)
    else:
        dst.symlink_to(src.resolve(), target_is_directory=True)


def find(src: Path, task: str, rel: str) -> Path | None:
    # the original download, then the GTG2Vid processed data (G2G2Vid/Dataset/EgoPER/<task>),
    # which ships official training/validation/test splits for all five tasks
    bases = [b for name in TASK_DIRS[task] for b in (src / name, src / "EgoPer" / "EgoPER" / name)]
    for base in bases + [src / "G2G2Vid" / "Dataset" / "EgoPER" / task]:
        p = base / rel
        if p.exists():
            return p
    return None


def read_split(p: Path | None) -> list[str]:
    return [] if p is None else [x.strip() for x in p.read_text().splitlines() if x.strip()]


def parse_task_graphs(path: Path) -> dict[str, list[tuple[int, int]]]:
    out = {}
    for m in re.finditer(r"(?m)^(\w+):\s*\nEdges: (.+)$", path.read_text()):
        out[m[1].lower()] = [tuple(e) for e in ast.literal_eval(m[2])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="..", help="folder holding EgoPer/, Tea/, Pinwheel/ ...")
    ap.add_argument("--out", default="data/EgoPER")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    meta_dir = src / "EgoPer" / "EgoPER"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("annotation.json", "task_graph.txt"):
        if (meta_dir / name).exists() and not (out / name).exists():
            shutil.copy2(meta_dir / name, out / name)
    ann = json.loads((out / "annotation.json").read_text())

    graphs = parse_task_graphs(out / "task_graph.txt")
    for task, edges in graphs.items():
        ours = sorted(TASK_GRAPHS[task]["edges"])
        if sorted(edges) != ours:
            print(f"!! task graph for {task} differs from task_graphs.py: "
                  f"file-only {sorted(set(edges) - set(ours))}, ours-only {sorted(set(ours) - set(edges))}")

    meta = {}
    for task in EGOPER_TASKS:
        vids = sorted(s["video_id"] for s in ann[task]["segments"])
        tdir = out / task
        tdir.mkdir(exist_ok=True)
        videos = find(src, task, "trim_videos")
        if videos:
            link_dir(tdir / "trim_videos", videos)
        feats = next((p for p in [find(src, task, f"{task}_i3d_2048/features_10fps"),
                                  find(src, task, "features_10fps")] if p), None)
        if feats:
            link_dir(tdir / "features_10fps", feats)

        train, test = read_split(find(src, task, "training.txt")), read_split(find(src, task, "test.txt"))
        shipped_val = read_split(find(src, task, "validation.txt"))
        source = "missing"
        if train and test:
            derived = [v for v in vids if "_normal_" in v and v not in train and v not in test]
            val = shipped_val or derived
            for name, ids in (("training", train), ("validation", val), ("test", test)):
                (tdir / f"{name}.txt").write_text("\n".join(ids) + "\n")
            source = ("official training/validation/test" if shipped_val else
                      "official training/test, validation = remaining normal videos")
            if shipped_val and sorted(shipped_val) != sorted(derived):
                print(f"!! {task}: shipped validation differs from the remaining normal videos")
        n_vid = len(list((tdir / "trim_videos").glob("*.mp4"))) if (tdir / "trim_videos").exists() else 0
        n_feat = len(list((tdir / "features_10fps").glob("*.npy"))) if (tdir / "features_10fps").exists() else 0
        meta[task] = {"annotated": len(vids), "videos": n_vid, "i3d_features": n_feat, "splits": source}
        if source != "missing":
            meta[task]["split_sizes"] = {n: len(read_split(tdir / f"{n}.txt"))
                                         for n in ("training", "validation", "test")}
        print(f"{task:11s} annotated {len(vids):3d}  videos {n_vid:3d}  i3d {n_feat:3d}  splits: {source}")
    (out / "prepare_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
