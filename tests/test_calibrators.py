import numpy as np
import pytest
from scipy.special import expit

from ovd_calib.calibrators import (
    IdentityCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    make_calibrator,
    safe_logit,
)
from ovd_calib.errors import ConfigError, InsufficientCalibrationData, NotFittedError, ValidationError


def _data(n=20000, a=2.0, b=-0.5, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.01, 0.99, n)
    p_true = expit(a * safe_logit(s) + b)
    y = (rng.random(n) < p_true).astype(float)
    return s, y, p_true


def test_platt_recovers_parameters():
    s, y, _ = _data()
    c = PlattCalibrator(target_smoothing=False).fit(s, y)
    assert c.a == pytest.approx(2.0, abs=0.1)
    assert c.b == pytest.approx(-0.5, abs=0.1)
    assert c.params()["converged"] is True
    assert c.params()["at_lower_bound"] is False


def test_platt_smoothing_finite_under_separation():
    s = np.r_[np.full(30, 0.1), np.full(30, 0.9)]
    y = np.r_[np.zeros(30), np.ones(30)]
    c = PlattCalibrator().fit(s, y)
    p = c.predict(s)
    assert np.isfinite(c.a) and np.isfinite(c.b)
    assert 0 < p.min() < 0.1 and 0.9 < p.max() < 1  # smoothed targets: 1/32 and 31/32


def test_isotonic_monotone_and_bounded():
    s, y, p_true = _data(5000)
    c = IsotonicCalibrator().fit(s, y)
    grid = np.linspace(0, 1, 201)
    p = c.predict(grid)
    assert np.all(np.diff(p) >= -1e-12)
    assert p.min() >= 0 and p.max() <= 1
    assert np.mean(np.abs(c.predict(s) - p_true)) < 0.05


def test_calibration_improves_miscalibrated_scores():
    from ovd_calib.metrics import adaptive_ece

    s, y, _ = _data(20000, seed=1)
    s2, y2, _ = _data(20000, seed=2)
    raw = adaptive_ece(s2, y2)
    for c in (PlattCalibrator(), IsotonicCalibrator()):
        c.fit(s, y)
        assert adaptive_ece(c.predict(s2), y2) < raw / 3


def test_insufficient_samples():
    s = np.linspace(0.1, 0.9, 30)
    y = np.r_[np.ones(5), np.zeros(25)]
    with pytest.raises(InsufficientCalibrationData) as e:
        PlattCalibrator(min_positives=10, min_negatives=10).fit(s, y, context="ctx")
    assert e.value.n_pos == 5 and e.value.n_neg == 25 and "ctx" in str(e.value)
    with pytest.raises(InsufficientCalibrationData):
        IsotonicCalibrator(min_positives=1, min_negatives=26).fit(s, y)


def test_input_validation():
    c = PlattCalibrator(min_positives=1, min_negatives=1)
    with pytest.raises(ValidationError, match="binary"):
        c.fit([0.1, 0.2], [0, 2])
    with pytest.raises(ValidationError, match=r"\[0, 1\]"):
        c.fit([0.1, 1.2], [0, 1])
    with pytest.raises(ValidationError, match="NaN"):
        c.fit([0.1, np.nan], [0, 1])
    with pytest.raises(ValidationError, match="length"):
        c.fit([0.1, 0.2], [0])
    with pytest.raises(NotFittedError):
        IsotonicCalibrator().predict([0.5])
    with pytest.raises(ConfigError):
        PlattCalibrator(min_positives=0)


def test_identity_and_factory():
    c = IdentityCalibrator().fit([0.2, 0.7], [0, 1])
    np.testing.assert_array_equal(c.predict([0.2, 0.7]), [0.2, 0.7])
    assert isinstance(make_calibrator("isotonic", target_smoothing=True), IsotonicCalibrator)
    with pytest.raises(ConfigError):
        make_calibrator("temperature")


def test_extreme_scores_handled():
    s = np.r_[np.zeros(20), np.ones(20)]
    y = np.r_[np.zeros(20), np.ones(20)]
    for c in (PlattCalibrator(), IsotonicCalibrator()):
        p = c.fit(s, y).predict([0.0, 1.0])
        assert np.all(np.isfinite(p))


# ---------------- Platt positive-slope constraint (regression tests) ---------------- #
def _labels_from(s, a, b, seed):
    rng = np.random.default_rng(seed)
    return (rng.random(s.size) < expit(a * safe_logit(s) + b)).astype(float)


def test_platt_positive_association_interior_solution():
    s = np.random.default_rng(0).uniform(0.02, 0.98, 5000)
    y = _labels_from(s, 1.5, 0.3, 1)
    c = PlattCalibrator().fit(s, y)
    assert c.a > 1.0 and not c.at_lower_bound


def test_platt_negative_association_hits_lower_bound():
    s = np.random.default_rng(0).uniform(0.02, 0.98, 5000)
    y = _labels_from(s, -2.0, 0.0, 2)  # higher score -> LESS likely correct
    c = PlattCalibrator(min_slope=1e-3).fit(s, y)
    assert c.a == pytest.approx(1e-3) and c.a > 0
    assert c.at_lower_bound is True and c.params()["at_lower_bound"] is True
    p = c.predict(np.sort(s))
    assert np.all(np.diff(p) >= 0) and p[-1] > p[0]  # still increasing, never inverted
    assert np.ptp(p) < 0.05  # nearly constant: transfer of ranking info is impossible
    assert p.mean() == pytest.approx(y.mean(), abs=0.03)


def test_platt_perfect_separation_finite_and_interior():
    s = np.r_[np.linspace(0.01, 0.4, 40), np.linspace(0.6, 0.99, 40)]
    y = np.r_[np.zeros(40), np.ones(40)]
    c = PlattCalibrator().fit(s, y)
    assert np.isfinite(c.a) and np.isfinite(c.b) and c.a > 0 and not c.at_lower_bound
    p = c.predict(s)
    assert p[:40].max() < 0.5 < p[40:].min()


def test_platt_extreme_confidences():
    s = np.r_[0.0, 1e-15, 1e-9, 0.5, 1 - 1e-9, 1 - 1e-15, 1.0, np.random.default_rng(3).uniform(size=200)]
    y = np.r_[0, 0, 0, 1, 1, 1, 1, (np.random.default_rng(4).random(200) < 0.5).astype(int)]
    c = PlattCalibrator(min_positives=5, min_negatives=5).fit(s, y)
    p = c.predict(s)
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1))
    assert c.predict([1e-9])[0] < c.predict([1 - 1e-9])[0]


@pytest.mark.parametrize("assoc", [2.0, 0.2, -1.0])
def test_platt_predictions_monotone_and_rank_preserving(assoc):
    rng = np.random.default_rng(5)
    s = rng.uniform(1e-6, 1 - 1e-6, 3000)
    y = _labels_from(s, assoc, 0.0, 6)
    c = PlattCalibrator().fit(s, y)
    grid = np.linspace(1e-6, 1 - 1e-6, 2001)
    assert np.all(np.diff(c.predict(grid)) > 0)  # strictly increasing
    p = c.predict(s)
    np.testing.assert_array_equal(np.argsort(s, kind="stable"), np.argsort(p, kind="stable"))


def test_platt_preserves_ap():
    from ovd_calib.detection_metrics import average_precision

    rng = np.random.default_rng(7)
    s = rng.uniform(0.01, 0.99, 400)
    y = _labels_from(s, -1.0, 0.0, 8).astype(bool)  # even with negative association
    c = PlattCalibrator().fit(s, y.astype(float))
    assert average_precision(c.predict(s), y, int(y.sum())) == pytest.approx(average_precision(s, y, int(y.sum())))


@pytest.mark.parametrize("bad", [0, -1e-3, float("nan"), float("inf"), True, "0.1"])
def test_platt_min_slope_validation(bad):
    with pytest.raises(ConfigError, match="min_slope"):
        PlattCalibrator(min_slope=bad)
