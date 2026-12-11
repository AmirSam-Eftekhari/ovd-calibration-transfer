"""One-to-one detection-to-ground-truth matching (COCO-style greedy).

For each (prompt set, image, category) group:

1. Detections are processed in descending score order; ties are broken by the
   original detection index (deterministic).
2. A detection is a true positive (TP) if some *unmatched*, non-crowd GT box
   of the same category has IoU >= ``iou_threshold``; it takes the unmatched
   GT with the highest IoU (ties -> lowest GT index). Each GT box is matched
   at most once.
3. Otherwise, if it has IoU >= threshold with an *already matched* non-crowd
   GT box, it is a ``duplicate``.
4. Otherwise, if it covers a crowd region (intersection / detection area >=
   threshold, the COCO crowd convention), it is ``ignored_crowd`` and is
   excluded from calibration (matching COCOeval, which ignores such detections).
5. Otherwise it is a false positive (``fp``).

Calibration label: TP -> 1, fp -> 0, duplicate -> 0 (``duplicate_policy:
negative``, the COCO convention: a duplicate is not a correct detection) or
excluded (``duplicate_policy: exclude``). Crowd-ignored detections are always
excluded. GT boxes that no detection matched are *missed objects*; they have
no score and therefore cannot enter detection-level calibration — they are
reported separately via recall/AP (see ``detection_metrics.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .errors import ConfigError
from .io import Detections, GroundTruth

STATUS_TP = "tp"
STATUS_FP = "fp"
STATUS_DUPLICATE = "duplicate"
STATUS_IGNORED = "ignored_crowd"
ALL_STATUSES = (STATUS_TP, STATUS_FP, STATUS_DUPLICATE, STATUS_IGNORED)


def _xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    return np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], axis=1)


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = _xywh_to_xyxy(a), _xywh_to_xyxy(b)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes in COCO [x, y, w, h] format. Shape (len(a), len(b))."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = _intersection(a, b)
    area_a = a[:, 2] * a[:, 3]
    area_b = b[:, 2] * b[:, 3]
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union


def ioa_matrix(dets: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Intersection over *detection* area (COCO crowd convention)."""
    dets = np.asarray(dets, dtype=np.float64).reshape(-1, 4)
    regions = np.asarray(regions, dtype=np.float64).reshape(-1, 4)
    if len(dets) == 0 or len(regions) == 0:
        return np.zeros((len(dets), len(regions)))
    inter = _intersection(dets, regions)
    return inter / (dets[:, 2] * dets[:, 3])[:, None]


def match_group(
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_is_crowd: np.ndarray,
    iou_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match detections of one (image, category) group to its GT boxes.

    Returns, aligned with the *input* detection order:
      status (object array of STATUS_*), matched_gt (int index into gt_boxes, -1 if
      none; for duplicates the GT it duplicates; for crowd the crowd region),
      match_overlap (IoU for tp/duplicate, IoA for crowd, best non-crowd IoU for fp).
    """
    det_boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    det_scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gt_is_crowd = np.asarray(gt_is_crowd, dtype=bool).reshape(-1)
    n, m = len(det_boxes), len(gt_boxes)
    if len(det_scores) != n or len(gt_is_crowd) != m:
        raise ValueError("Length mismatch between boxes and scores/crowd flags")

    status = np.full(n, STATUS_FP, dtype=object)
    matched = np.full(n, -1, dtype=np.int64)
    overlap = np.zeros(n, dtype=np.float64)
    if n == 0:
        return status, matched, overlap

    if m == 0:
        # No GT of this class in this image: every detection is a false positive.
        # (Fast path; identical to the general loop's result, and it matters for
        # independent_class_queries where most (image, class) groups have no GT.)
        return status, matched, overlap

    regular = np.flatnonzero(~gt_is_crowd)
    crowd = np.flatnonzero(gt_is_crowd)
    ious = iou_matrix(det_boxes, gt_boxes[regular])  # (n, |regular|)
    ioas = ioa_matrix(det_boxes, gt_boxes[crowd])  # (n, |crowd|)
    gt_taken = np.zeros(len(regular), dtype=bool)

    # Descending score, ties broken by original index (stable sort).
    order = np.argsort(-det_scores, kind="stable")
    for d in order:
        row = ious[d] if len(regular) else np.zeros(0)
        if len(row):
            free = np.where(~gt_taken & (row >= iou_threshold), row, -1.0)
            j = int(np.argmax(free))  # argmax returns first max -> lowest index on ties
            if free[j] >= iou_threshold:
                gt_taken[j] = True
                status[d], matched[d], overlap[d] = STATUS_TP, regular[j], row[j]
                continue
            taken = np.where(gt_taken & (row >= iou_threshold), row, -1.0)
            j = int(np.argmax(taken))
            if taken[j] >= iou_threshold:
                status[d], matched[d], overlap[d] = STATUS_DUPLICATE, regular[j], row[j]
                continue
        if len(crowd):
            k = int(np.argmax(ioas[d]))
            if ioas[d, k] >= iou_threshold:
                status[d], matched[d], overlap[d] = STATUS_IGNORED, crowd[k], ioas[d, k]
                continue
        overlap[d] = float(row.max()) if len(row) else 0.0
    return status, matched, overlap


@dataclass
class MatchResult:
    detections: pd.DataFrame
    """All retained detections with columns: status, label (float; NaN if excluded),
    in_calibration (bool), matched_ann_id (-1 if none), match_overlap."""
    gt_stats: pd.DataFrame
    """One row per (prompt_id, image_id, category_id) with non-crowd GT:
    n_gt, n_tp (matched GT), n_missed."""
    filter_summary: Dict[str, int] = field(default_factory=dict)


CAP_POLICY_PER_IMAGE_CATEGORY = "per_image_per_category"
CAP_POLICY_NONE = "none"


def apply_score_filter_and_cap(
    table: pd.DataFrame, min_score: float, max_dets_per_image_category: Optional[int]
) -> Tuple[pd.DataFrame, Dict]:
    """Apply ``min_score`` then a per-(prompt set, image, category) top-k cap.

    The cap is applied *within each category* (COCOeval's per-image,
    per-category maxDets convention), so detections of one category can never
    displace detections of another. Ties in score are broken by ``det_id``.
    ``None`` disables the cap. The same policy applies to every prompt set.
    Returns the filtered table (sorted by det_id) and a summary that includes
    per-prompt-set counts.
    """
    n_input_by_prompt = table.groupby("prompt_id").size()
    kept = table[table["score"] >= min_score]
    n_after_score_by_prompt = kept.groupby("prompt_id").size()
    if max_dets_per_image_category is not None and len(kept):
        kept = (
            kept.sort_values(
                ["prompt_id", "image_id", "category_id", "score", "det_id"],
                ascending=[True, True, True, False, True],
            )
            .groupby(["prompt_id", "image_id", "category_id"], sort=False)
            .head(max_dets_per_image_category)
        )
    kept = kept.sort_values("det_id").reset_index(drop=True)
    n_kept_by_prompt = kept.groupby("prompt_id").size()
    per_prompt = {}
    for pid in sorted(n_input_by_prompt.index):
        n_in = int(n_input_by_prompt.get(pid, 0))
        n_sc = int(n_after_score_by_prompt.get(pid, 0))
        n_k = int(n_kept_by_prompt.get(pid, 0))
        per_prompt[pid] = {"n_input": n_in, "n_removed_min_score": n_in - n_sc,
                           "n_removed_cap": n_sc - n_k, "n_retained": n_k}
    summary = {
        "min_score": float(min_score),
        "cap_policy": CAP_POLICY_NONE if max_dets_per_image_category is None else CAP_POLICY_PER_IMAGE_CATEGORY,
        "max_dets_per_image_category": max_dets_per_image_category,
        "n_input_detections": int(len(table)),
        "n_removed_min_score": int(len(table) - int(n_after_score_by_prompt.sum())),
        "n_removed_cap": int(int(n_after_score_by_prompt.sum()) - len(kept)),
        "n_retained_detections": int(len(kept)),
        "per_prompt_set": per_prompt,
    }
    return kept, summary


def match_detections(
    gt: GroundTruth,
    dets: Detections,
    iou_threshold: float = 0.5,
    duplicate_policy: str = "negative",
    min_score: float = 0.0,
    max_dets_per_image_category: Optional[int] = None,
) -> MatchResult:
    """Match all detections; see module docstring for semantics.

    ``min_score`` and ``max_dets_per_image_category`` (see
    :func:`apply_score_filter_and_cap`) are applied *before* matching,
    identically for all prompt sets and splits; removed counts are reported in
    ``filter_summary`` (and copied into the run manifest by the pipeline).
    """
    if not (0.0 < iou_threshold <= 1.0):
        raise ConfigError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    if duplicate_policy not in ("negative", "exclude"):
        raise ConfigError(f"duplicate_policy must be 'negative' or 'exclude', got {duplicate_policy!r}")
    if not (0.0 <= min_score <= 1.0):
        raise ConfigError(f"min_score must be in [0, 1], got {min_score}")
    if max_dets_per_image_category is not None and (
        isinstance(max_dets_per_image_category, bool)
        or not isinstance(max_dets_per_image_category, int)
        or max_dets_per_image_category < 1
    ):
        raise ConfigError(
            f"max_dets_per_image_category must be a positive integer or null, got {max_dets_per_image_category!r}"
        )

    table, summary = apply_score_filter_and_cap(dets.table, min_score, max_dets_per_image_category)

    run_images = set(int(i) for i in dets.image_ids)
    ann = gt.annotations[gt.annotations["image_id"].isin(run_images)]
    ann_groups = {k: g for k, g in ann.groupby(["image_id", "category_id"], sort=False)}
    empty_ann = ann.iloc[0:0]

    status = np.empty(len(table), dtype=object)
    matched_ann = np.full(len(table), -1, dtype=np.int64)
    overlap = np.zeros(len(table), dtype=np.float64)
    tp_ann_ids = {p: set() for p in dets.prompt_ids}

    for (pid, iid, cid), g in table.groupby(["prompt_id", "image_id", "category_id"], sort=False):
        a = ann_groups.get((iid, cid), empty_ann)
        st, mt, ov = match_group(
            g[["x", "y", "w", "h"]].to_numpy(),
            g["score"].to_numpy(),
            a[["x", "y", "w", "h"]].to_numpy(),
            a["iscrowd"].to_numpy().astype(bool),
            iou_threshold,
        )
        idx = g.index.to_numpy()
        status[idx] = st
        overlap[idx] = ov
        ann_ids = a["ann_id"].to_numpy()
        matched_ann[idx] = np.where(mt >= 0, ann_ids[np.clip(mt, 0, None)] if len(ann_ids) else -1, -1)
        tp_ann_ids[pid].update(int(x) for x in matched_ann[idx][st == STATUS_TP])

    out = table.copy()
    out["status"] = status
    out["matched_ann_id"] = matched_ann
    out["match_overlap"] = overlap
    in_cal = out["status"].isin([STATUS_TP, STATUS_FP])
    if duplicate_policy == "negative":
        in_cal |= out["status"] == STATUS_DUPLICATE
    out["in_calibration"] = in_cal
    out["label"] = np.where(in_cal, (out["status"] == STATUS_TP).astype(float), np.nan)

    # GT coverage per prompt set (for recall; missed objects never enter calibration).
    reg = ann[ann["iscrowd"] == 0]
    gt_rows = []
    for pid in dets.prompt_ids:
        hit = reg["ann_id"].isin(tp_ann_ids[pid])
        agg = (
            reg.assign(hit=hit.astype(int))
            .groupby(["image_id", "category_id"], sort=True)["hit"]
            .agg(n_gt="size", n_tp="sum")
            .reset_index()
        )
        agg.insert(0, "prompt_id", pid)
        gt_rows.append(agg)
    gt_stats = pd.concat(gt_rows, ignore_index=True) if gt_rows else pd.DataFrame(
        columns=["prompt_id", "image_id", "category_id", "n_gt", "n_tp"]
    )
    gt_stats["n_missed"] = gt_stats["n_gt"] - gt_stats["n_tp"]
    for s in ALL_STATUSES:
        summary[f"n_{s}"] = int((out["status"] == s).sum())
    return MatchResult(detections=out, gt_stats=gt_stats, filter_summary=summary)
