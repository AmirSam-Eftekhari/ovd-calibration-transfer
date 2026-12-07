"""Detection-level calibration metrics.

These metrics are computed over *detections* (scored predictions) only, with
binary labels from :mod:`ovd_calib.matching`. Missed ground-truth objects have
no score and are invisible to these metrics; see :mod:`detection_metrics` for
recall/AP.

Implemented:

* ``brier_score`` – mean squared error between probability and label.
* ``adaptive_ece`` – expected calibration error with *equal-mass* (adaptive)
  bins: detections sorted by confidence and split into ``n_bins`` contiguous
  bins whose sizes differ by at most one; ECE = sum_b (n_b / N) |mean(p_b) -
  mean(y_b)|. This is the binary, single-score analogue of the adaptive
  binning of Nguyen & O'Connor (2015) / Nixon et al. (2019).
* ``ece_equal_width`` – classic ECE with equal-width bins on [0, 1]
  (reported for reference only).
* ``negative_log_likelihood`` – binary cross-entropy with probability clipping.

NOT implemented: LaECE (localisation-aware ECE, Kuzucu et al., 2024), D-ECE
or any IoU-weighted variant. The metrics here use binary TP/FP labels at a
single IoU threshold and must not be reported as LaECE.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .errors import ValidationError


def _check(p, y) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValidationError(f"probabilities ({p.shape}) and labels ({y.shape}) differ in length")
    if p.size == 0:
        raise ValidationError("cannot compute a calibration metric on zero samples")
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValidationError("probabilities must be finite and in [0, 1]")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValidationError("labels must be binary 0/1 without NaN")
    return p, y


def brier_score(p, y) -> float:
    p, y = _check(p, y)
    return float(np.mean((p - y) ** 2))


def negative_log_likelihood(p, y, eps: float = 1e-12) -> float:
    p, y = _check(p, y)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def _equal_mass_bins(p: np.ndarray, n_bins: int):
    order = np.argsort(p, kind="stable")
    return np.array_split(order, n_bins)


def adaptive_ece(p, y, n_bins: int = 15) -> float:
    p, y = _check(p, y)
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValidationError(f"n_bins must be a positive integer, got {n_bins!r}")
    if p.size < n_bins:
        raise ValidationError(
            f"adaptive ECE with {n_bins} bins needs at least {n_bins} samples, got {p.size}"
        )
    n = p.size
    ece = 0.0
    for idx in _equal_mass_bins(p, n_bins):
        ece += len(idx) / n * abs(p[idx].mean() - y[idx].mean())
    return float(ece)


def ece_equal_width(p, y, n_bins: int = 15) -> float:
    p, y = _check(p, y)
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValidationError(f"n_bins must be a positive integer, got {n_bins!r}")
    # Bin b covers [b/B, (b+1)/B); the last bin also includes 1.0.
    b = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    n = p.size
    ece = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            ece += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(ece)


def reliability_table(p, y, n_bins: int = 15) -> Dict[str, list]:
    """Per-bin (equal-mass) mean confidence, accuracy and count, for plotting."""
    p, y = _check(p, y)
    rows = {"bin": [], "count": [], "mean_confidence": [], "fraction_positive": [], "lo": [], "hi": []}
    for k, idx in enumerate(_equal_mass_bins(p, min(n_bins, p.size))):
        rows["bin"].append(k)
        rows["count"].append(int(len(idx)))
        rows["mean_confidence"].append(float(p[idx].mean()))
        rows["fraction_positive"].append(float(y[idx].mean()))
        rows["lo"].append(float(p[idx].min()))
        rows["hi"].append(float(p[idx].max()))
    return rows


METRICS = ("brier", "adaptive_ece", "ece_equal_width", "nll")


def all_metrics(p, y, n_bins: int = 15) -> Dict[str, float]:
    return {
        "brier": brier_score(p, y),
        "adaptive_ece": adaptive_ece(p, y, n_bins),
        "ece_equal_width": ece_equal_width(p, y, n_bins),
        "nll": negative_log_likelihood(p, y),
    }
