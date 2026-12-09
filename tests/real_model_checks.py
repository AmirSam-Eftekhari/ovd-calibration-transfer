"""Comparison helpers for the opt-in real-model invariance test.

These helpers are plain functions (no torch, no model) so that their ability to FAIL on
differences in query indices, scores and every box coordinate is itself tested with
mock data in ``test_real_model_checks_mocked.py``. That mock test validates the checker only;
it is not evidence about OWLv2.

TOLERANCES (``SCORE_ATOL``, ``BOX_ATOL_PX``) -- why these values
----------------------------------------------------------------
Setting: same checkpoint, same image, same tensor shapes, class B's text identical in both
prompt sets. Mathematically class B's logits are then identical, and boxes never depend on the
text at all (the box head sees only the image). Remaining differences can only be
floating-point noise (non-deterministic GPU kernels, TF32 convolutions).
* Scores: float32 epsilon is ~1.2e-7. Allowing ~1e-4 accumulated relative error through the
  vision transformer on logits of magnitude <~ 10 gives a logit error <~ 1e-3, and since
  d sigmoid / d logit <= 0.25 a score error <~ 2.5e-4. ``SCORE_ATOL = 1e-3`` keeps a ~4x margin.
* Boxes: normalised coordinates carry a few 1e-6 of noise; pixel coordinates are scaled by
  max(height, width) (640 in the test), giving <~ 6e-3 px. ``BOX_ATOL_PX = 0.05`` px keeps
  a margin of roughly 8x.
Both are conservative engineering estimates that have NOT been calibrated on a real run. A real
cross-class dependency would change scores by orders of magnitude more than 1e-3 and boxes by
whole pixels, so these tolerances separate noise from leakage. If a real run exceeds them,
inspect the reported maximum differences instead of loosening the tolerance blindly.
All comparisons use absolute tolerance only (``rtol=0``).
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

SCORE_ATOL = 1e-3
BOX_ATOL_PX = 0.05
COORDS = ("x1", "y1", "x2", "y2")

View = Dict[Tuple[int, int], Tuple[float, Tuple[float, float, float, float]]]


def class_view(detections: Iterable[dict], prompt_id: str, category_id: int) -> View:
    """(image_id, query_index) -> (score, (x1, y1, x2, y2)) for one prompt set and class.

    Detections store COCO xywh; converted to corner format so x2 = x + w and y2 = y + h are
    compared directly. Requires ``query_index`` and rejects a query listed twice."""
    out: View = {}
    for d in detections:
        if d["prompt_id"] != prompt_id or d["category_id"] != category_id:
            continue
        if "query_index" not in d:
            raise AssertionError("detections lack query_index; cannot match queries across prompt sets")
        key = (int(d["image_id"]), int(d["query_index"]))
        if key in out:
            raise AssertionError(f"query {key} appears twice for prompt {prompt_id!r}, class {category_id}")
        x, y, w, h = d["bbox"]
        out[key] = (float(d["score"]), (float(x), float(y), float(x + w), float(y + h)))
    return out


def assert_class_invariant(
    detections: Iterable[dict], prompt_a: str, prompt_b: str, category_id: int,
    score_atol: float = SCORE_ATOL, box_atol_px: float = BOX_ATOL_PX,
) -> dict:
    """For a NON-target class: identical query indices, equivalent scores, equivalent x1,y1,x2,y2.
    Returns a summary (query count, max score / per-coordinate box differences) for reporting."""
    detections = list(detections)
    a = class_view(detections, prompt_a, category_id)
    b = class_view(detections, prompt_b, category_id)
    assert len(a) > 0, f"no detections for class {category_id} under prompt set {prompt_a!r}; test is vacuous"
    if a.keys() != b.keys():
        only_a, only_b = sorted(a.keys() - b.keys()), sorted(b.keys() - a.keys())
        raise AssertionError(
            f"query indices differ for class {category_id}: {len(only_a)} only under {prompt_a!r} "
            f"(e.g. {only_a[:3]}), {len(only_b)} only under {prompt_b!r} (e.g. {only_b[:3]})")
    keys = sorted(a)
    sa = np.array([a[k][0] for k in keys]); sb = np.array([b[k][0] for k in keys])
    ba = np.array([a[k][1] for k in keys]); bb = np.array([b[k][1] for k in keys])
    max_score = float(np.abs(sa - sb).max())
    assert max_score <= score_atol, (
        f"class {category_id} scores differ: max |diff| = {max_score:.3e} > atol {score_atol:.1e}")
    max_box_by_coord = {}
    for j, name in enumerate(COORDS):
        max_box = float(np.abs(ba[:, j] - bb[:, j]).max())
        max_box_by_coord[name] = max_box
        assert max_box <= box_atol_px, (
            f"class {category_id} box coordinate {name} differs: max |diff| = {max_box:.3e} px > "
            f"atol {box_atol_px:.1e} px")
    return {"n_compared_queries": len(keys), "max_score_diff": max_score, "max_box_diff_px": max_box_by_coord}


def assert_class_changed(
    detections: Iterable[dict], prompt_a: str, prompt_b: str, category_id: int,
    score_atol: float = SCORE_ATOL,
) -> None:
    """Target-class sensitivity check for CONTROLLED (mock) data only. It is deliberately NOT used on
    real-model output: a fixed score threshold on random-noise images is not a justified expectation
    (a real run showed a target-class max score change of 4.15e-4, below this threshold, for car ->
    automobile). Real-model non-vacuity is established by differing token ids, non-empty non-target
    detections and the successful non-target comparison instead."""
    detections = list(detections)
    a = class_view(detections, prompt_a, category_id)
    b = class_view(detections, prompt_b, category_id)
    common = sorted(a.keys() & b.keys())
    assert common, f"no shared queries for target class {category_id}"
    diff = max(abs(a[k][0] - b[k][0]) for k in common)
    assert diff > score_atol, (
        f"target class {category_id} scores did not change (max |diff| = {diff:.3e}); "
        "the prompt change had no visible effect, so the invariance test would be vacuous")
