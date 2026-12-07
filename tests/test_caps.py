"""Regression tests: detection caps are per image AND per category (COCO maxDets),
identical for every prompt set, recorded, and can be disabled."""
import numpy as np
import pytest

from ovd_calib.io import parse_detections, parse_ground_truth, parse_prompt_sets
from ovd_calib.matching import apply_score_filter_and_cap, match_detections


@pytest.fixture
def crowded():
    gt = parse_ground_truth({
        "images": [{"id": 1}, {"id": 2}],
        "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "cat"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]}],
    })
    ps = parse_prompt_sets({"prompt_sets": [
        {"id": "p", "category_prompts": {"1": "a photo of a car", "2": "a photo of a cat"}},
        {"id": "q", "category_prompts": {"1": "a photo of an automobile", "2": "a photo of a cat"}}]},
        gt.categories)
    dets = []
    for pid in ("p", "q"):
        # 10 high-scoring car detections ...
        dets += [{"image_id": 1, "prompt_id": pid, "category_id": 1, "bbox": [100 + 5 * i, 0, 10, 10],
                  "score": 0.9 - 0.01 * i} for i in range(10)]
        # ... and 2 low-scoring cat detections, one of which is a true positive.
        dets += [{"image_id": 1, "prompt_id": pid, "category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.2},
                 {"image_id": 1, "prompt_id": pid, "category_id": 2, "bbox": [50, 50, 10, 10], "score": 0.1}]
    d = parse_detections({"meta": {"image_ids": [1, 2], "prompt_ids": ["p", "q"]}, "detections": dets}, gt, ps)
    return gt, d


def test_one_category_cannot_suppress_another(crowded):
    gt, d = crowded
    kept, summary = apply_score_filter_and_cap(d.table, 0.0, 3)
    for pid in ("p", "q"):
        k = kept[kept.prompt_id == pid]
        assert (k.category_id == 1).sum() == 3     # car capped at 3
        assert (k.category_id == 2).sum() == 2     # both low-score cat detections survive
    # Sanity check that the test is meaningful: a GLOBAL top-3 would have removed every cat.
    t = d.table[d.table.prompt_id == "p"]
    assert (t.nlargest(3, "score").category_id == 2).sum() == 0
    assert summary["n_removed_cap"] == 2 * 7
    assert summary["per_prompt_set"]["p"]["n_removed_cap"] == 7


def test_capped_cat_tp_is_still_matched(crowded):
    gt, d = crowded
    m = match_detections(gt, d, max_dets_per_image_category=3)
    cats = m.detections[m.detections.category_id == 2]
    assert (cats.status == "tp").sum() == 2  # one per prompt set
    assert m.gt_stats.n_missed.sum() == 0


def test_cap_keeps_highest_scores_with_deterministic_ties(crowded):
    gt, d = crowded
    t = d.table.copy()
    t.loc[t.category_id == 1, "score"] = 0.5  # all ties
    kept, _ = apply_score_filter_and_cap(t, 0.0, 2)
    k = kept[(kept.prompt_id == "p") & (kept.category_id == 1)]
    assert list(k.det_id) == sorted(t[(t.prompt_id == "p") & (t.category_id == 1)].det_id)[:2]


def test_cap_disabled(crowded):
    gt, d = crowded
    kept, summary = apply_score_filter_and_cap(d.table, 0.0, None)
    assert len(kept) == len(d.table) and summary["cap_policy"] == "none" and summary["n_removed_cap"] == 0


def test_same_policy_for_all_prompt_sets(crowded):
    gt, d = crowded
    _, s = apply_score_filter_and_cap(d.table, 0.15, 3)
    assert s["per_prompt_set"]["p"] == s["per_prompt_set"]["q"]
    assert s["per_prompt_set"]["p"] == {"n_input": 12, "n_removed_min_score": 1, "n_removed_cap": 7, "n_retained": 4}
