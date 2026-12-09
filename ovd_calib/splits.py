"""Image-level calibration/test splitting with leakage checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from .errors import ConfigError, LeakageError, ValidationError


@dataclass(frozen=True)
class ImageSplit:
    calibration: np.ndarray
    test: np.ndarray

    def to_dict(self):
        return {
            "calibration": self.calibration.tolist(),
            "test": self.test.tolist(),
        }


def split_images(
    image_ids: Iterable[int],
    calibration_fraction: float,
    seed: int,
    method: str = "random",
    annotations: Optional[pd.DataFrame] = None,
    stratify_categories: Optional[Sequence[int]] = None,
) -> ImageSplit:
    ids = np.unique(np.asarray(list(image_ids), dtype=np.int64))

    if not (0.0 < calibration_fraction < 1.0):
        raise ConfigError(
            f"calibration_fraction must be in (0, 1), got {calibration_fraction}"
        )

    if ids.size < 2:
        raise ValidationError(f"need at least 2 images to split, got {ids.size}")

    n_cal = int(round(calibration_fraction * ids.size))
    if n_cal < 1 or n_cal >= ids.size:
        raise ValidationError(
            f"calibration_fraction={calibration_fraction} with "
            f"{ids.size} images leaves an empty split"
        )

    if method == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(ids)
        calibration = np.sort(perm[:n_cal])
        test = np.sort(perm[n_cal:])

    elif method == "multilabel_stratified":
        if annotations is None or stratify_categories is None:
            raise ConfigError(
                "multilabel_stratified requires annotations and stratify_categories"
            )

        categories = sorted(set(int(c) for c in stratify_categories))
        if not categories:
            raise ConfigError("stratify_categories must not be empty")

        required = {"image_id", "category_id", "iscrowd"}
        missing = required - set(annotations.columns)
        if missing:
            raise ValidationError(
                f"annotations missing required columns: {sorted(missing)}"
            )

        # One binary label per target category and image.
        labels = np.zeros((ids.size, len(categories)), dtype=np.uint8)
        image_positions = {int(image_id): i for i, image_id in enumerate(ids)}
        category_positions = {
            category_id: j for j, category_id in enumerate(categories)
        }

        valid = annotations.loc[
            (annotations["iscrowd"] == 0)
            & annotations["category_id"].isin(categories),
            ["image_id", "category_id"],
        ].drop_duplicates()

        for row in valid.itertuples(index=False):
            image_id = int(row.image_id)
            category_id = int(row.category_id)

            position = image_positions.get(image_id)
            if position is not None:
                labels[position, category_positions[category_id]] = 1

        # Integer test_size preserves the exact requested split size.
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1,
            test_size=ids.size - n_cal,
            random_state=seed,
        )

        calibration_idx, test_idx = next(
            splitter.split(np.zeros((ids.size, 1)), labels)
        )

        calibration = np.sort(ids[calibration_idx])
        test = np.sort(ids[test_idx])

    else:
        raise ConfigError(
            f"unknown split method {method!r}; "
            "expected 'random' or 'multilabel_stratified'"
        )

    split = ImageSplit(
        calibration=calibration,
        test=test,
    )
    assert_disjoint(split.calibration, split.test)

    if len(split.calibration) != n_cal or len(split.test) != ids.size - n_cal:
        raise ValidationError("split produced unexpected partition sizes")

    return split


def assert_disjoint(cal_ids: Iterable[int], test_ids: Iterable[int]) -> None:
    overlap = np.intersect1d(
        np.asarray(list(cal_ids)),
        np.asarray(list(test_ids)),
    )
    if overlap.size:
        raise LeakageError(
            f"{overlap.size} image(s) appear in both calibration and test "
            f"sets, e.g. {overlap[:5].tolist()}"
        )