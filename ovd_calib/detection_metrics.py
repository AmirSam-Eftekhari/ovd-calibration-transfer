"""Recall and average precision — reported *separately* from calibration.

Calibration metrics only see scored detections. Missed objects (false
negatives) are accounted for here. These functions use COCO conventions at a
single IoU threshold: duplicates count as false positives (regardless of the
calibration ``duplicate_policy``), crowd-ignored detections are removed, and
AP uses 101-point interpolated precision. They are a single-threshold
re-implementation, not a substitute for ``pycocotools`` COCOeval AP@[.5:.95].
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .matching import STATUS_IGNORED, STATUS_TP

RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int, tie_order=None) -> float:
    """101-point interpolated AP for one category. NaN if n_gt == 0."""
    if n_gt <= 0:
        return float("nan")
    scores = np.asarray(scores, dtype=np.float64)
    is_tp = np.asarray(is_tp, dtype=bool)
    if scores.size == 0:
        return 0.0
    tie = np.arange(scores.size) if tie_order is None else np.asarray(tie_order)
    order = np.lexsort((tie, -scores))
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
    # precision envelope (monotone non-increasing from the right)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    q = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(q.mean())


def detection_summary(
    detections: pd.DataFrame,
    gt_stats: pd.DataFrame,
    prompt_id: str,
    image_ids: Iterable[int],
    score_col: str = "score",
) -> Dict[str, float]:
    """mAP@IoU (mean over categories with GT), recall, and missed-object counts
    for one prompt set restricted to ``image_ids``."""
    image_ids = set(int(i) for i in image_ids)
    d = detections[(detections["prompt_id"] == prompt_id) & detections["image_id"].isin(image_ids)]
    d = d[d["status"] != STATUS_IGNORED]
    g = gt_stats[(gt_stats["prompt_id"] == prompt_id) & gt_stats["image_id"].isin(image_ids)]
    n_gt_by_cat = g.groupby("category_id")["n_gt"].sum()
    aps = {}
    for cid, n_gt in n_gt_by_cat.items():
        dc = d[d["category_id"] == cid]
        aps[int(cid)] = average_precision(
            dc[score_col].to_numpy(), (dc["status"] == STATUS_TP).to_numpy(), int(n_gt), dc["det_id"].to_numpy()
        )
    n_gt = int(g["n_gt"].sum())
    n_tp = int(g["n_tp"].sum())
    return {
        "map": float(np.nanmean(list(aps.values()))) if aps else float("nan"),
        "n_categories_with_gt": len(aps),
        "n_gt": n_gt,
        "n_matched_gt": n_tp,
        "n_missed_gt": n_gt - n_tp,
        "recall": n_tp / n_gt if n_gt else float("nan"),
        "n_detections": int(len(d)),
    }
