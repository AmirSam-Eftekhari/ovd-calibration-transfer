import numpy as np
import pytest
import pandas as pd

from ovd_calib.splits import split_images
from ovd_calib.bootstrap import ClusterIndex, percentile_ci, resample_positions
from ovd_calib.errors import ConfigError, LeakageError, ValidationError
from ovd_calib.splits import assert_disjoint, split_images


def test_split_disjoint_complete_deterministic():
    ids = range(1, 101)
    s1 = split_images(ids, 0.3, seed=7)
    s2 = split_images(ids, 0.3, seed=7)
    s3 = split_images(ids, 0.3, seed=8)
    assert len(s1.calibration) == 30 and len(s1.test) == 70
    assert not set(s1.calibration) & set(s1.test)
    assert set(s1.calibration) | set(s1.test) == set(ids)
    np.testing.assert_array_equal(s1.calibration, s2.calibration)
    assert not np.array_equal(s1.calibration, s3.calibration)


@pytest.mark.parametrize("ids, frac, exc", [
    ([1], 0.5, ValidationError), ([1, 2, 3], 0.0, ConfigError),
    ([1, 2, 3], 1.0, ConfigError), ([1, 2], 0.1, ValidationError),
])
def test_split_errors(ids, frac, exc):
    with pytest.raises(exc):
        split_images(ids, frac, seed=0)


def test_leakage_detected():
    with pytest.raises(LeakageError, match="1 image"):
        assert_disjoint([1, 2], [2, 3])


def test_cluster_index_gathers_whole_clusters_with_multiplicity():
    row_cluster = np.array([5, 3, 5, 9, 3, 5])
    idx = ClusterIndex.build(row_cluster, np.array([3, 5, 7, 9]))  # 7 has no rows
    assert list(idx.count) == [2, 3, 0, 1]
    got = idx.gather(np.array([1, 1, 2, 0]))
    assert sorted(row_cluster[got].tolist()) == [3, 3, 5, 5, 5, 5, 5, 5]
    assert len(idx.gather(np.array([2]))) == 0
    with pytest.raises(ValidationError):
        ClusterIndex.build(np.array([1, 2]), np.array([1]))
    with pytest.raises(ValidationError):
        ClusterIndex.build(np.array([1]), np.array([1, 1]))


def test_resample_deterministic():
    a = resample_positions(np.random.default_rng(3), 10)
    b = resample_positions(np.random.default_rng(3), 10)
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() < 10


def test_percentile_ci():
    r = np.r_[np.arange(1, 101, dtype=float), np.nan]
    ci = percentile_ci(r, 50.0, 0.9)
    assert ci["n_valid"] == 100
    assert ci["ci_low"] == pytest.approx(np.quantile(np.arange(1, 101), 0.05))
    assert ci["ci_high"] == pytest.approx(np.quantile(np.arange(1, 101), 0.95))
    assert np.isnan(percentile_ci(np.array([np.nan, 1.0]), 1.0, 0.95)["ci_low"])


def test_cluster_bootstrap_wider_than_naive_for_correlated_data():
    """With strong within-image correlation, image resampling gives a larger SE
    than (incorrectly) resampling detections independently."""
    rng = np.random.default_rng(0)
    n_img, per = 200, 20
    img_effect = rng.normal(0, 1, n_img)
    vals = np.repeat(img_effect, per) + rng.normal(0, 0.1, n_img * per)
    clusters = np.repeat(np.arange(n_img), per)
    ci_idx = ClusterIndex.build(clusters, np.arange(n_img))
    cl, naive = [], []
    for _ in range(300):
        cl.append(vals[ci_idx.gather(resample_positions(rng, n_img))].mean())
        naive.append(vals[rng.integers(0, vals.size, vals.size)].mean())
    assert np.std(cl) > 3 * np.std(naive)


def test_multilabel_stratified_split_preserves_label_prevalence():
    rng = np.random.default_rng(42)
    image_ids = np.arange(1, 1001)

    categories = [3, 4, 63, 72, 77]
    probabilities = [0.107, 0.032, 0.039, 0.041, 0.043]

    rows = []
    for image_id in image_ids:
        for category_id, probability in zip(categories, probabilities):
            if rng.random() < probability:
                rows.append({
                    "image_id": image_id,
                    "category_id": category_id,
                    "iscrowd": 0,
                })

    annotations = pd.DataFrame(rows)

    split1 = split_images(
        image_ids,
        0.5,
        seed=20261203,
        method="multilabel_stratified",
        annotations=annotations,
        stratify_categories=categories,
    )

    split2 = split_images(
        image_ids,
        0.5,
        seed=20261203,
        method="multilabel_stratified",
        annotations=annotations,
        stratify_categories=categories,
    )

    np.testing.assert_array_equal(split1.calibration, split2.calibration)
    np.testing.assert_array_equal(split1.test, split2.test)

    assert len(split1.calibration) == 500
    assert len(split1.test) == 500

    for category_id in categories:
        positive_images = set(
            annotations.loc[
                (annotations.category_id == category_id)
                & (annotations.iscrowd == 0),
                "image_id",
            ]
        )

        total_rate = len(positive_images) / len(image_ids)
        cal_rate = len(positive_images & set(split1.calibration)) / 500
        test_rate = len(positive_images & set(split1.test)) / 500

        assert abs(cal_rate - total_rate) < 0.025
        assert abs(test_rate - total_rate) < 0.025