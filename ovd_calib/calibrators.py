"""Post-hoc binary calibrators for detection confidence scores.

All calibrators map a raw detector score in [0, 1] to a calibrated
probability that the detection is a (non-duplicate) true positive.

* :class:`IdentityCalibrator` – no-op baseline ("uncalibrated").
* :class:`PlattCalibrator` – PRIMARY method. Logistic regression on
  logit(score), p = sigmoid(a * logit(s) + b), fitted by maximum likelihood
  with Platt (1999)'s smoothed targets t+ = (N+ + 1)/(N+ + 2),
  t- = 1/(N- + 2) (finite under perfect separation). The slope is constrained
  to a >= ``min_slope`` > 0 (bound-constrained L-BFGS-B), so the mapping is
  strictly increasing and preserves the score ranking. If the unconstrained
  optimum has a <= min_slope (e.g. scores negatively associated with
  correctness) the fit stops at the bound; this is recorded in
  ``params()["at_lower_bound"]`` and must be reported, because the
  calibrated scores are then nearly constant.
* :class:`IsotonicCalibrator` – SECONDARY analysis. Monotone non-decreasing step function
  (pool-adjacent-violators via scikit-learn), clipped outside the fitted range.

Every fit checks that there are at least ``min_positives`` positives and
``min_negatives`` negatives and raises :class:`InsufficientCalibrationData`
otherwise. Callers decide whether to skip or abort; nothing is silently
replaced by a fallback.
"""

from __future__ import annotations

from typing import Dict, Type

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from .errors import ConfigError, InsufficientCalibrationData, NotFittedError, ValidationError

# Scores are clipped to [LOGIT_EPS, 1 - LOGIT_EPS] before the logit. Scores closer
# than this to 0 or 1 (including exactly 0/1) collapse to the same logit and thus
# to the same calibrated value (ties); all other orderings are preserved.
LOGIT_EPS = 1e-12


def safe_logit(p: np.ndarray, eps: float = LOGIT_EPS) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def _validate_scores(scores: np.ndarray, name: str = "scores") -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(s)):
        raise ValidationError(f"{name} contain NaN or inf")
    if s.size and (s.min() < 0.0 or s.max() > 1.0):
        raise ValidationError(f"{name} must lie in [0, 1]; got range [{s.min()}, {s.max()}]")
    return s


def _validate_labels(labels: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if y.shape[0] != n:
        raise ValidationError(f"labels length {y.shape[0]} != scores length {n}")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValidationError("labels must be binary (0/1) with no NaN")
    return y


class BaseCalibrator:
    name = "base"

    def __init__(self, min_positives: int = 10, min_negatives: int = 10):
        if min_positives < 1 or min_negatives < 1:
            raise ConfigError("min_positives and min_negatives must be >= 1")
        self.min_positives = int(min_positives)
        self.min_negatives = int(min_negatives)
        self._fitted = False

    def _check_counts(self, y: np.ndarray, context: str) -> None:
        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        if n_pos < self.min_positives or n_neg < self.min_negatives:
            raise InsufficientCalibrationData(n_pos, n_neg, self.min_positives, self.min_negatives, context)

    def fit(self, scores, labels, context: str = "") -> "BaseCalibrator":
        s = _validate_scores(scores)
        y = _validate_labels(labels, len(s))
        self._check_counts(y, context)
        self._fit(s, y)
        self._fitted = True
        return self

    def predict(self, scores) -> np.ndarray:
        if not self._fitted:
            raise NotFittedError(f"{type(self).__name__} must be fitted before predict()")
        s = _validate_scores(scores)
        return np.clip(self._predict(s), 0.0, 1.0)

    def params(self) -> Dict[str, float]:
        return {}

    def _fit(self, s: np.ndarray, y: np.ndarray) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _predict(self, s: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


class IdentityCalibrator(BaseCalibrator):
    """Returns raw scores. Fitting only validates inputs (no count requirement)."""

    name = "identity"

    def __init__(self, **_ignored):
        super().__init__(1, 1)

    def fit(self, scores, labels, context: str = "") -> "IdentityCalibrator":
        s = _validate_scores(scores)
        _validate_labels(labels, len(s))
        self._fitted = True
        return self

    def _predict(self, s):
        return s


class PlattCalibrator(BaseCalibrator):
    """p = sigmoid(a * logit(score) + b)."""

    name = "platt"

    def __init__(
        self,
        min_positives: int = 10,
        min_negatives: int = 10,
        target_smoothing: bool = True,
        min_slope: float = 1e-3,
    ):
        super().__init__(min_positives, min_negatives)
        if not (isinstance(min_slope, (int, float)) and not isinstance(min_slope, bool)
                and np.isfinite(min_slope) and min_slope > 0):
            raise ConfigError(f"Platt min_slope must be a finite number > 0, got {min_slope!r}")
        self.target_smoothing = bool(target_smoothing)
        self.min_slope = float(min_slope)
        self.a: float | None = None
        self.b: float | None = None
        self.at_lower_bound: bool | None = None
        self.converged: bool | None = None

    def _fit(self, s, y):
        z = safe_logit(s)
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        if self.target_smoothing:
            t = np.where(y == 1, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
        else:
            t = y

        def nll(theta):
            a, b = theta
            f = a * z + b
            # log(1+exp(f)) - t*f, numerically stable; gradient analytic.
            loss = np.logaddexp(0.0, f) - t * f
            p = expit(f)
            g = p - t
            return loss.mean(), np.array([(g * z).mean(), g.mean()])

        res = minimize(
            nll,
            x0=np.array([max(1.0, self.min_slope), 0.0]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(self.min_slope, None), (None, None)],
        )
        if not np.all(np.isfinite(res.x)):
            raise RuntimeError(f"Platt scaling optimisation diverged: {res.message}")
        self.a, self.b = float(res.x[0]), float(res.x[1])
        self.converged = bool(res.success)
        # Active bound: a sits (numerically) on min_slope.
        self.at_lower_bound = bool(self.a <= self.min_slope * (1.0 + 1e-6) + 1e-12)

    def _predict(self, s):
        return expit(self.a * safe_logit(s) + self.b)

    def params(self):
        return {"a": self.a, "b": self.b, "min_slope": self.min_slope,
                "at_lower_bound": self.at_lower_bound, "converged": self.converged}


class IsotonicCalibrator(BaseCalibrator):
    """Monotone non-decreasing mapping; ties in output can change rankings (and AP)."""

    name = "isotonic"

    def __init__(self, min_positives: int = 10, min_negatives: int = 10):
        super().__init__(min_positives, min_negatives)
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")

    def _fit(self, s, y):
        self._iso.fit(s, y)

    def _predict(self, s):
        return self._iso.predict(s)

    def params(self):
        return {"n_thresholds": int(len(self._iso.X_thresholds_))}


CALIBRATORS: Dict[str, Type[BaseCalibrator]] = {
    "identity": IdentityCalibrator,
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
}


def make_calibrator(name: str, **kwargs) -> BaseCalibrator:
    if name not in CALIBRATORS:
        raise ConfigError(f"Unknown calibrator {name!r}; choose from {sorted(CALIBRATORS)}")
    if name == "isotonic":
        kwargs.pop("target_smoothing", None)
        kwargs.pop("min_slope", None)
    return CALIBRATORS[name](**kwargs)
