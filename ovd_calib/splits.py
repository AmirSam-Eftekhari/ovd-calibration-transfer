"""Image-level calibration/test splitting with leakage checks.

The split is made over *image ids*, once, and shared by every prompt set.
So a calibrator fitted on prompt A's calibration images is always evaluated
on prompt B's *test* images: no image contributes to both fitting and
evaluation, even across prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .errors import ConfigError, LeakageError, ValidationError


@dataclass(frozen=True)
class ImageSplit:
    calibration: np.ndarray  # sorted int64 image ids
    test: np.ndarray

    def to_dict(self):
        return {"calibration": self.calibration.tolist(), "test": self.test.tolist()}


def split_images(image_ids: Iterable[int], calibration_fraction: float, seed: int) -> ImageSplit:
    ids = np.unique(np.asarray(list(image_ids), dtype=np.int64))
    if not (0.0 < calibration_fraction < 1.0):
        raise ConfigError(f"calibration_fraction must be in (0, 1), got {calibration_fraction}")
    if ids.size < 2:
        raise ValidationError(f"need at least 2 images to split, got {ids.size}")
    n_cal = int(round(calibration_fraction * ids.size))
    if n_cal < 1 or n_cal >= ids.size:
        raise ValidationError(
            f"calibration_fraction={calibration_fraction} with {ids.size} images leaves an empty split"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids)
    split = ImageSplit(calibration=np.sort(perm[:n_cal]), test=np.sort(perm[n_cal:]))
    assert_disjoint(split.calibration, split.test)
    return split


def assert_disjoint(cal_ids: Iterable[int], test_ids: Iterable[int]) -> None:
    overlap = np.intersect1d(np.asarray(list(cal_ids)), np.asarray(list(test_ids)))
    if overlap.size:
        raise LeakageError(
            f"{overlap.size} image(s) appear in both calibration and test sets, e.g. {overlap[:5].tolist()}"
        )
