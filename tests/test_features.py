import numpy as np
import pytest

from sousvision.features import available, export_folder, load_features, parse_feature_set, subsample


def test_subsample_takes_every_tenth_row_and_matches_siglip_length():
    x = np.arange(25)[:, None]
    # SigLIP keeps frames[::10] of the 10 fps frames: 0, 10, 20 -> 3 rows
    assert subsample(x).ravel().tolist() == [0, 10, 20]
    assert subsample(np.arange(30)[:, None]).ravel().tolist() == [0, 10, 20]
    assert subsample(np.arange(31)[:, None]).ravel().tolist() == [0, 10, 20, 30]
    assert subsample(np.arange(10)[:, None], fps=2).ravel().tolist() == [0, 5]


def test_export_folder_checks_lengths(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    np.save(src / "a.npy", np.arange(40, dtype=np.float16).reshape(20, 2))
    out = tmp_path / "out"
    w = export_folder(src, out, n_frames=lambda v: 20)
    assert w == {"a": (20, 2)}
    y = np.load(out / "a.npy")
    assert y.dtype == np.float16 and y[:, 0].tolist() == [0, 20]
    with pytest.raises(ValueError):
        export_folder(src, out, n_frames=lambda v: 19)


def test_concat_normalises_parts_and_filters_videos(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    np.save(a / "v1.npy", np.full((4, 3), 5.0, np.float32))
    np.save(b / "v1.npy", np.full((3, 2), 0.1, np.float16))
    np.save(a / "v2.npy", np.ones((4, 3), np.float32))
    dirs = parse_feature_set(f"{a}+{b}")
    assert available(dirs, ["v2", "v1"]) == ["v1"]
    x = load_features(dirs, "v1")
    assert x.shape == (3, 5) and x.dtype == np.float32
    assert np.allclose(np.linalg.norm(x[:, :3], axis=1), 1)
    assert np.allclose(np.linalg.norm(x[:, 3:], axis=1), 1)
    assert np.allclose(load_features([a], "v1"), 5.0)  # one folder: as stored


def _load_study():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "recognition_study.py"
    spec = importlib.util.spec_from_file_location("recognition_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_study_picks_variant_by_cv_and_reports_held_out_splits():
    study = _load_study()
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(4, 8))

    def video():
        y = np.repeat([0, 1, 2, 3, 0], 5)
        return (centres[y] + 0.3 * rng.normal(size=(len(y), 8))).astype(np.float32), y

    data = {s: tuple(map(list, zip(*[video() for _ in range(n)])))
            for s, n in (("training", 4), ("validation", 1), ("test", 2))}
    rep = study.study([0, 1, 2, 3], data, windows=[1, 3], Cs=[1.0], n_folds=2, log=lambda *_: None)
    assert len(rep["cv"]) == 4  # 2 proto + 2 logreg
    assert rep["best"]["cv_step_acc"] == max(r["cv_step_acc"] for r in rep["cv"])
    assert rep["best"]["test"]["step_acc"] > 0.8 and "validation" in rep["baseline_proto_w1"]
    assert "per frame" in study.live_note("siglip") and "clip encoder" in study.live_note("siglip+i3d")
