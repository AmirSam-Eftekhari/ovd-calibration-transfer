"""MOCK tests of the comparison helpers used by the opt-in real-model test.

They show that the checker FAILS when query indices, scores, or ANY single box coordinate differ
beyond tolerance (box-only differences included) and passes within tolerance. They validate the
checker only; nothing here says anything about real OWLv2 behaviour.
"""
import copy

import pytest
from real_model_checks import (BOX_ATOL_PX, SCORE_ATOL, assert_class_changed, assert_class_invariant,
                               class_view)


def _dets():
    out = []
    for pid in ("base", "alt"):
        for img in (1, 2):
            for q in range(6):
                out.append({"image_id": img, "prompt_id": pid, "category_id": 2, "query_index": q,
                            "score": 0.1 + 0.1 * q, "bbox": [10.0 + q, 20.0 + 2 * q, 30.0 + q, 40.0]})
    return out


def _alt(dets, fn):
    out = copy.deepcopy(dets)
    for d in out:
        if d["prompt_id"] == "alt" and d["image_id"] == 2 and d["query_index"] == 3:
            fn(d)
    return out


def test_identical_passes_and_noise_within_tolerance_passes():
    d = _dets()
    summ = assert_class_invariant(d, "base", "alt", 2)
    assert summ["n_compared_queries"] == 12 and summ["max_score_diff"] == 0.0
    noisy = _alt(d, lambda x: (x.update(score=x["score"] + SCORE_ATOL / 10),
                               x.update(bbox=[v + BOX_ATOL_PX / 10 for v in x["bbox"]])))
    assert_class_invariant(noisy, "base", "alt", 2)


def test_score_difference_fails():
    with pytest.raises(AssertionError, match="scores differ"):
        assert_class_invariant(_alt(_dets(), lambda x: x.update(score=x["score"] + 5 * SCORE_ATOL)),
                               "base", "alt", 2)


@pytest.mark.parametrize("idx, name", [(0, "x1"), (1, "y1"), (2, "x2"), (3, "y2")])
def test_box_only_difference_fails_for_every_coordinate(idx, name):
    """Scores are identical; only ONE corner coordinate moves by 1 px. Must still fail."""
    def move(x):
        x, y, w, h = x["bbox"]
        # corner format x1,y1,x2,y2 = x, y, x+w, y+h; shift exactly one corner by 1 px
        x1, y1, x2, y2 = x, y, x + w, y + h
        c = [x1, y1, x2, y2]
        c[idx] += 1.0
        return [c[0], c[1], c[2] - c[0], c[3] - c[1]]

    d = _alt(_dets(), lambda x: x.update(bbox=move(x)))
    with pytest.raises(AssertionError, match=f"box coordinate {name} differs"):
        assert_class_invariant(d, "base", "alt", 2)


def test_query_index_mismatch_fails():
    d = [x for x in _dets() if not (x["prompt_id"] == "alt" and x["image_id"] == 1 and x["query_index"] == 0)]
    with pytest.raises(AssertionError, match="query indices differ"):
        assert_class_invariant(d, "base", "alt", 2)
    swapped = _alt(_dets(), lambda x: x.update(query_index=99))
    with pytest.raises(AssertionError, match="query indices differ"):
        assert_class_invariant(swapped, "base", "alt", 2)


def test_empty_duplicates_and_missing_query_index_fail():
    with pytest.raises(AssertionError, match="vacuous"):
        assert_class_invariant([], "base", "alt", 2)
    dup = _dets() + [copy.deepcopy(_dets()[0])]
    with pytest.raises(AssertionError, match="appears twice"):
        class_view(dup, "base", 2)
    nq = _dets()
    del nq[0]["query_index"]
    with pytest.raises(AssertionError, match="query_index"):
        class_view(nq, "base", 2)


def test_sensitivity_control():
    d = _dets()
    with pytest.raises(AssertionError, match="did not change"):
        assert_class_changed(d, "base", "alt", 2)
    assert_class_changed(_alt(d, lambda x: x.update(score=x["score"] + 0.2)), "base", "alt", 2)
    with pytest.raises(AssertionError, match="no shared queries"):
        assert_class_changed(d, "base", "alt", 7)


def test_target_sensitivity_controlled_mock():
    """Deterministic: target class changes by a KNOWN amount while the non-target class is untouched.
    (Real-model target sensitivity is only reported, never asserted by a fixed threshold.)"""
    d = copy.deepcopy(_dets())
    for x in d:
        if x["prompt_id"] == "alt":
            x["category_id"] = 2  # same class id; emulate target by editing scores below
    target = copy.deepcopy(d)
    for x in target:
        if x["prompt_id"] == "alt":
            x["score"] += 0.05
    assert_class_changed(target, "base", "alt", 2)
    with pytest.raises(AssertionError, match="scores differ"):
        assert_class_invariant(target, "base", "alt", 2)
    assert_class_invariant(d, "base", "alt", 2)
