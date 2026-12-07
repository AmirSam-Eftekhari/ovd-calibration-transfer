import numpy as np
import pytest

from ovd_calib.errors import ConfigError
from ovd_calib.matching import (
    STATUS_DUPLICATE,
    STATUS_FP,
    STATUS_IGNORED,
    STATUS_TP,
    ioa_matrix,
    iou_matrix,
    match_detections,
    match_group,
)


def test_iou_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5], [0, 0, 5, 5]])
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0, 25 / 100])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 4)
    np.testing.assert_allclose(ioa_matrix(np.array([[0, 0, 5, 5]]), a), [[1.0]])


def test_one_to_one_highest_score_wins_and_duplicate_flagged():
    gt = [[0, 0, 10, 10]]
    dets = [[1, 0, 10, 10], [0, 0, 10, 10]]  # second box is better aligned but lower score
    st, mt, ov = match_group(dets, [0.6, 0.9], gt, [False], 0.5)
    # Higher score (index 1) is processed first and takes the GT.
    assert list(st) == [STATUS_DUPLICATE, STATUS_TP]
    assert list(mt) == [0, 0]
    assert ov[1] == pytest.approx(1.0)


def test_each_gt_matched_at_most_once_and_best_iou_chosen():
    gt = [[0, 0, 10, 10], [2, 0, 10, 10]]
    dets = [[2, 0, 10, 10], [0, 0, 10, 10]]
    st, mt, _ = match_group(dets, [0.9, 0.8], gt, [False, False], 0.5)
    assert list(st) == [STATUS_TP, STATUS_TP]
    assert list(mt) == [1, 0]  # det 0 takes its exact GT (1), det 1 gets the other


def test_threshold_is_inclusive_and_below_is_fp():
    gt = [[0, 0, 10, 10]]
    # IoU exactly 0.5: overlap 10x(20/3)... construct w=20 box covering gt: IoU = 100/200
    st, _, ov = match_group([[0, 0, 20, 10]], [0.5], gt, [False], 0.5)
    assert ov[0] == pytest.approx(0.5) and st[0] == STATUS_TP
    st, _, _ = match_group([[0, 0, 21, 10]], [0.5], gt, [False], 0.5)
    assert st[0] == STATUS_FP


def test_ties_are_deterministic_by_index():
    gt = [[0, 0, 10, 10]]
    st, _, _ = match_group([[0, 0, 10, 10], [0, 0, 10, 10]], [0.7, 0.7], gt, [False], 0.5)
    assert list(st) == [STATUS_TP, STATUS_DUPLICATE]


def test_crowd_ignored_and_regular_gt_preferred():
    gt = [[0, 0, 100, 100], [0, 0, 10, 10]]
    crowd = [True, False]
    st, mt, _ = match_group([[0, 0, 10, 10], [50, 50, 10, 10]], [0.9, 0.8], gt, crowd, 0.5)
    assert list(st) == [STATUS_TP, STATUS_IGNORED]
    assert list(mt) == [1, 0]


def test_empty_groups():
    st, mt, ov = match_group(np.zeros((0, 4)), [], [[0, 0, 1, 1]], [False], 0.5)
    assert len(st) == 0
    st, _, _ = match_group([[0, 0, 1, 1]], [0.4], np.zeros((0, 4)), [], 0.5)
    assert list(st) == [STATUS_FP]


def test_match_detections_end_to_end(parsed):
    gt, _, d = parsed
    res = match_detections(gt, d, iou_threshold=0.5)
    t = res.detections.set_index("det_id")
    assert t.loc[0, "status"] == STATUS_TP and t.loc[0, "matched_ann_id"] == 10
    assert t.loc[1, "status"] == STATUS_DUPLICATE and t.loc[1, "label"] == 0.0
    assert t.loc[2, "status"] == STATUS_FP  # cat detection far from cat GT
    assert t.loc[3, "status"] == STATUS_IGNORED and np.isnan(t.loc[3, "label"])
    assert not t.loc[3, "in_calibration"]
    # categories are matched separately: prompt b's dog at GT 11 is TP
    assert t.loc[4, "status"] == STATUS_TP and t.loc[4, "matched_ann_id"] == 11
    gs = res.gt_stats.set_index(["prompt_id", "image_id", "category_id"])
    assert gs.loc[("a", 1, 1), "n_gt"] == 2 and gs.loc[("a", 1, 1), "n_tp"] == 1
    assert gs.loc[("a", 1, 2), "n_missed"] == 1
    assert gs.loc[("b", 1, 2), "n_tp"] == 0  # missed under prompt b: no detection at all
    assert ("a", 2, 1) not in gs.index  # crowd-only GT is not counted
    assert res.filter_summary["n_tp"] == 2 and res.filter_summary["n_duplicate"] == 1


def test_duplicate_policy_exclude(parsed):
    gt, _, d = parsed
    t = match_detections(gt, d, duplicate_policy="exclude").detections.set_index("det_id")
    assert not t.loc[1, "in_calibration"] and np.isnan(t.loc[1, "label"])


def test_filters_reported(parsed):
    gt, _, d = parsed
    res = match_detections(gt, d, min_score=0.6, max_dets_per_image_category=1)
    s = res.filter_summary
    assert s["n_removed_min_score"] == 2  # scores 0.3 and 0.5
    assert s["n_removed_cap"] == 1  # prompt a, image 1, dog: keeps only the 0.9 detection
    assert s["n_retained_detections"] == 2
    assert s["cap_policy"] == "per_image_per_category"
    assert s["per_prompt_set"]["a"] == {"n_input": 4, "n_removed_min_score": 2, "n_removed_cap": 1, "n_retained": 1}
    assert s["per_prompt_set"]["b"] == {"n_input": 1, "n_removed_min_score": 0, "n_removed_cap": 0, "n_retained": 1}


def test_no_cap_by_default_and_policy_recorded(parsed):
    gt, _, d = parsed
    s = match_detections(gt, d).filter_summary
    assert s["cap_policy"] == "none" and s["n_removed_cap"] == 0 and s["n_retained_detections"] == 5


@pytest.mark.parametrize("kw", [{"iou_threshold": 0.0}, {"iou_threshold": 1.5},
                                {"duplicate_policy": "x"}, {"min_score": -1},
                                {"max_dets_per_image_category": 0},
                                {"max_dets_per_image_category": True},
                                {"max_dets_per_image_category": 2.5}])
def test_bad_matching_config(parsed, kw):
    gt, _, d = parsed
    with pytest.raises(ConfigError):
        match_detections(gt, d, **kw)
