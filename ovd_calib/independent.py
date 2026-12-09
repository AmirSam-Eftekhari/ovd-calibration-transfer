"""independent_class_queries: class-conditional candidates from raw OWLv2 outputs.

Hugging Face ``post_process_object_detection`` takes ``max`` over the text-class
dimension, so every image query (box) is assigned to ONE class. Changing the
prompt of class A can then change which detections class B receives (cross-class
competition). This module instead treats every (query, class) pair as its own
candidate:

    score[q, c] = sigmoid(logits[q, c])      # independent per class
    box[q]      = pred_boxes[q]              # same box for every class

so the scores and boxes of class B depend only on column B of ``logits`` (and on
``pred_boxes``), never on the other classes' columns. A single query may yield
candidates for several classes. This is class-conditional *proposal scoring*; it
is NOT the conventional mutually exclusive post-processed OWLv2 detector output.
No NMS is applied.

Box convention (identical to the verified padding-aware HF convention):
``pred_boxes`` are normalised (cx, cy, w, h) relative to the image padded to a
square (bottom/right padding); pixel xyxy = corners * max(height, width).

Everything is vectorised with NumPy; the only Python loop is over chunks of
classes (``class_chunk_size``), which bounds memory and does not change the
numerical result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import expit

from .errors import ConfigError

INDEP_FILTER_KEYS = (
    "n_queries", "n_query_class_pairs", "n_below_threshold", "n_candidates",
    "n_dropped_degenerate", "n_dropped_outside_image", "n_kept_partially_outside",
    "n_truncated_by_cap", "n_written",
)


def to_numpy(x: Any) -> np.ndarray:
    """Tensor / ndarray / nested list -> float64 ndarray (no torch import needed)."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "float") and hasattr(x, "numpy"):
        x = x.float()  # e.g. bfloat16 tensors cannot be converted directly
    return np.asarray(x, dtype=np.float64)


def scale_boxes_padded(pred_boxes: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """Normalised padded-square (cx, cy, w, h) -> pixel xyxy in original-image coordinates.

    ``image_size`` is (width, height) of the ORIGINAL image.
    """
    w_img, h_img = image_size
    side = float(max(w_img, h_img))
    cx, cy, bw, bh = (pred_boxes[:, i] for i in range(4))
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1) * side


@dataclass
class CandidateSet:
    query_index: np.ndarray   # (n,) int64, index of the image query
    class_index: np.ndarray   # (n,) int64, position in the class/prompt order
    score: np.ndarray         # (n,) float64
    xyxy: np.ndarray          # (n, 4) float64 pixels, original image coordinates

    def __len__(self) -> int:
        return int(self.score.shape[0])


def independent_class_candidates(
    logits: Any,
    pred_boxes: Any,
    image_size: Tuple[int, int],
    score_threshold: float,
    top_k_per_category: Optional[int] = None,
    class_chunk_size: Optional[int] = None,
) -> Tuple[CandidateSet, Dict[str, int]]:
    """Independent per-class candidates for ONE image.

    Steps: finite checks -> per-class sigmoid -> ``score > score_threshold``
    (strict, like HF) -> box scaling -> degenerate / outside-image checks ->
    optional per-class top-k (descending score, ties by query index).
    Raises RuntimeError on non-finite logits or boxes (same policy as the
    max-class path).
    """
    if not (0.0 <= float(score_threshold) <= 1.0):
        raise ConfigError(f"score_threshold must be in [0, 1], got {score_threshold!r}")
    if top_k_per_category is not None and (
        isinstance(top_k_per_category, bool) or not isinstance(top_k_per_category, (int, np.integer))
        or top_k_per_category < 1
    ):
        raise ConfigError(f"top_k_per_category must be a positive integer or None, got {top_k_per_category!r}")
    if class_chunk_size is not None and (
        isinstance(class_chunk_size, bool) or not isinstance(class_chunk_size, (int, np.integer))
        or class_chunk_size < 1
    ):
        raise ConfigError(f"class_chunk_size must be a positive integer or None, got {class_chunk_size!r}")

    lg, bx = to_numpy(logits), to_numpy(pred_boxes)
    if lg.ndim == 3:
        if lg.shape[0] != 1:
            raise RuntimeError(f"expected batch size 1, got logits of shape {lg.shape}")
        lg = lg[0]
    if bx.ndim == 3:
        if bx.shape[0] != 1:
            raise RuntimeError(f"expected batch size 1, got pred_boxes of shape {bx.shape}")
        bx = bx[0]
    if lg.ndim != 2 or bx.ndim != 2 or bx.shape[1] != 4 or lg.shape[0] != bx.shape[0]:
        raise RuntimeError(f"unexpected output shapes: logits {lg.shape}, pred_boxes {bx.shape}; "
                           "need (n_queries, n_classes) and (n_queries, 4)")
    if not np.isfinite(lg).all():
        raise RuntimeError(f"non-finite logits from the model ({int((~np.isfinite(lg)).sum())} values)")
    if not np.isfinite(bx).all():
        raise RuntimeError(f"non-finite pred_boxes from the model ({int((~np.isfinite(bx)).sum())} values)")

    n_q, n_c = lg.shape
    w_img, h_img = image_size
    xyxy = scale_boxes_padded(bx, image_size)
    x1, y1, x2, y2 = (xyxy[:, i] for i in range(4))
    degenerate = (x2 <= x1) | (y2 <= y1)
    outside = ~degenerate & ((x1 >= w_img) | (y1 >= h_img) | (x2 <= 0) | (y2 <= 0))
    valid = ~degenerate & ~outside
    partial = valid & ((x1 < 0) | (y1 < 0) | (x2 > w_img) | (y2 > h_img))

    stats = dict.fromkeys(INDEP_FILTER_KEYS, 0)
    stats["n_queries"] = n_q
    stats["n_query_class_pairs"] = n_q * n_c
    chunk = n_c if class_chunk_size is None else int(class_chunk_size)
    chunk = max(1, chunk)
    parts_q, parts_c, parts_s = [], [], []
    for start in range(0, n_c, chunk):
        stop = min(n_c, start + chunk)
        scores = expit(lg[:, start:stop])                     # (Q, chunk) independent per class
        above = scores > float(score_threshold)
        stats["n_below_threshold"] += int((~above).sum())
        stats["n_candidates"] += int(above.sum())
        stats["n_dropped_degenerate"] += int((above & degenerate[:, None]).sum())
        stats["n_dropped_outside_image"] += int((above & outside[:, None]).sum())
        keep = above & valid[:, None]
        stats["n_kept_partially_outside"] += int((keep & partial[:, None]).sum())
        q, c_local = np.nonzero(keep)
        if q.size == 0:
            continue
        c = c_local + start
        s = scores[q, c_local]
        order = np.lexsort((q, -s, c))                         # class, then score desc, then query
        q, c, s = q[order], c[order], s[order]
        if top_k_per_category is not None:
            rank = np.arange(c.size) - np.searchsorted(c, c, side="left")
            ok = rank < int(top_k_per_category)
            stats["n_truncated_by_cap"] += int((~ok).sum())
            q, c, s = q[ok], c[ok], s[ok]
        parts_q.append(q), parts_c.append(c), parts_s.append(s)

    if parts_q:
        q_all, c_all, s_all = np.concatenate(parts_q), np.concatenate(parts_c), np.concatenate(parts_s)
    else:
        q_all = c_all = np.zeros(0, dtype=np.int64)
        s_all = np.zeros(0, dtype=np.float64)
    stats["n_written"] = int(s_all.size)
    return CandidateSet(q_all.astype(np.int64), c_all.astype(np.int64), s_all, xyxy[q_all]), stats


def candidates_to_detections(
    cands: CandidateSet, categories: Sequence[int], image_id: int, prompt_id: str
) -> List[Dict]:
    """CandidateSet -> detection dicts in the pipeline JSON schema (bbox = COCO xywh)."""
    if len(cands) == 0:
        return []
    cat = np.asarray(categories, dtype=np.int64)[cands.class_index].tolist()
    b = cands.xyxy
    xywh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1).tolist()
    return [
        {"image_id": int(image_id), "prompt_id": prompt_id, "category_id": c, "bbox": bb, "score": s,
         "query_index": qi}
        for c, bb, s, qi in zip(cat, xywh, cands.score.tolist(), cands.query_index.tolist())
    ]
