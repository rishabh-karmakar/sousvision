import numpy as np

from sousvision.egoper import metrics as M


def test_eda_counts_segments():
    gt_actions = np.array([1, 1, 2, 2, 3, 3])
    gt_errors = np.array([0, 0, 1, 1, 0, 0], bool)
    pred = np.array([0, 0, 0, 1, 1, 0], bool)  # seg 2 caught, seg 3 false alarm
    assert M.eda_counts(gt_actions, gt_errors, pred) == (2, 3)


def test_omission():
    iou, acc = M.omission_iou_acc({1, 2, 3, 4}, predicted_steps={1, 3, 4}, gt_omitted={2})
    assert (iou, acc) == (1.0, 1.0)
    iou, acc = M.omission_iou_acc({1, 2, 3, 4}, predicted_steps={1, 4}, gt_omitted={2})
    assert iou == 0.5 and acc == 1.0
    assert M.omission_iou_acc({1, 2}, {1, 2}, set()) == (1.0, 1.0)


def test_micro_auc_perfect():
    r = M.micro_auc([np.array([0.1, 0.9]), np.array([0.2, 0.8])],
                    [np.array([0, 1]), np.array([0, 1])])
    assert r["auc"] == 1.0


def test_match_alerts():
    m = M.match_alerts([5.0, 50.0, 100.0], [(3.0, 8.0), (40.0, 45.0), (200.0, 210.0)], tolerance_s=10)
    assert (m.tp, m.fp, m.fn) == (2, 1, 1)
    assert m.delays == [2.0, 10.0]


def test_bootstrap_ci_brackets_mean():
    lo, hi = M.bootstrap_ci([0.5, 0.6, 0.7, 0.8])
    assert lo <= 0.65 <= hi


def test_segmental_error_f1_matches_hand_count():
    import numpy as np
    from sousvision.egoper import metrics as M
    gt = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    # prediction: error run shifted by one frame (IoU 3/4 -> hit), plus a spurious error frame
    pr = np.array([0, 0, 0, 0, 1, 1, 1, 0, 1, 0])
    c = M.ed_segment_counts(gt, pr)
    # normal: pred runs [0,4) hit, [7,8) IoU 1/3 miss, [9,10) IoU 1/3 miss -> tp 1, fp 2, fn 1
    # error: pred runs [4,7) hit, [8,9) no overlap -> tp 1, fp 1, fn 0
    assert c.tolist() == [[1, 2, 1], [1, 1, 0]]
    f = M.ed_f1_from_counts(c)
    assert f["normal"] == 2 / 5 and f["error"] == 2 / 3
    assert abs(f["mean"] - (2 / 5 + 2 / 3) / 2) < 1e-12
    assert M.ed_f1_from_counts(M.ed_segment_counts(gt, gt))["mean"] == 1.0
    never = M.ed_f1_from_counts(M.ed_segment_counts(gt, np.zeros(10, int)))
    assert never["error"] == 0.0  # silence gets no credit on error segments
