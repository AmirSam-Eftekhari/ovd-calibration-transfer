import numpy as np
import pytest

from ovd_calib.detection_metrics import average_precision
from ovd_calib.errors import ValidationError
from ovd_calib.metrics import (
    adaptive_ece,
    all_metrics,
    brier_score,
    ece_equal_width,
    negative_log_likelihood,
    reliability_table,
)


def test_brier_known_values():
    assert brier_score([1, 0], [1, 0]) == 0.0
    assert brier_score([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert brier_score([0.8, 0.3, 0.6], [1, 0, 0]) == pytest.approx((0.04 + 0.09 + 0.36) / 3)


def test_adaptive_ece_hand_computed():
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    # 2 equal-mass bins: [0.1..0.4] mean p .25 acc .25; [0.6..0.9] mean p .75 acc .75 -> 0
    assert adaptive_ece(p, y, n_bins=2) == pytest.approx(0.0)
    # 4 bins: (.15,0),(.35,.5),(.65,1),(.85,.5) -> mean of |.15|,|.15|,|.35|,|.35| = .25
    assert adaptive_ece(p, y, n_bins=4) == pytest.approx(0.25)


def test_adaptive_vs_equal_width_differ_on_skewed_scores():
    p = np.r_[np.full(90, 0.05), np.linspace(0.5, 0.99, 10)]
    y = np.r_[np.zeros(85), np.ones(5), np.ones(10)]
    a, e = adaptive_ece(p, y, 10), ece_equal_width(p, y, 10)
    assert a != pytest.approx(e)
    # equal width: bin [0,.1): mean p .05, acc 5/90; upper bins all positives
    assert e >= 0


def test_equal_width_includes_one_in_last_bin():
    assert ece_equal_width([1.0, 1.0], [1, 1], 10) == pytest.approx(0.0)


def test_perfectly_calibrated_large_sample_near_zero():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200000)
    y = (rng.random(p.size) < p).astype(float)
    assert adaptive_ece(p, y, 15) < 0.01
    assert ece_equal_width(p, y, 15) < 0.01


def test_nll_clipping_finite():
    assert np.isfinite(negative_log_likelihood([0.0, 1.0], [1, 0]))
    assert negative_log_likelihood([0.5], [1]) == pytest.approx(np.log(2))


@pytest.mark.parametrize("p, y", [([], []), ([0.5], [1, 0]), ([1.2], [1]), ([np.nan], [1]), ([0.5], [0.5])])
def test_metric_validation(p, y):
    with pytest.raises(ValidationError):
        brier_score(p, y)


def test_adaptive_ece_bin_errors():
    with pytest.raises(ValidationError, match="at least 15 samples"):
        adaptive_ece([0.1, 0.2], [0, 1], 15)
    with pytest.raises(ValidationError):
        adaptive_ece([0.1, 0.2], [0, 1], 0)


def test_reliability_table_and_all_metrics():
    p = np.linspace(0, 1, 30)
    y = (p > 0.5).astype(float)
    t = reliability_table(p, y, 3)
    assert sum(t["count"]) == 30 and len(t["bin"]) == 3
    m = all_metrics(p, y, 3)
    assert set(m) == {"brier", "adaptive_ece", "ece_equal_width", "nll"}


def test_average_precision():
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    assert average_precision([0.9], [True], 2) == pytest.approx(51 / 101)  # recall .5, precision 1
    assert np.isnan(average_precision([0.9], [True], 0))
    assert average_precision([], [], 3) == 0.0
    # FP ranked first: precision at recall 1 is 0.5
    assert average_precision([0.9, 0.8], [False, True], 1) == pytest.approx(0.5)
