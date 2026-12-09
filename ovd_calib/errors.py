"""Exception types used across the package.

All validation problems raise a subclass of :class:`OVDCalibError` so that
callers can distinguish "your data/config is wrong" from programming errors.
"""


class OVDCalibError(Exception):
    """Base class for all package-specific errors."""


class ValidationError(OVDCalibError, ValueError):
    """Input data (ground truth, detections, prompts) is malformed or inconsistent."""


class ConfigError(OVDCalibError, ValueError):
    """The experiment configuration is malformed or contains invalid values."""


class InsufficientCalibrationData(OVDCalibError):
    """Too few positive or negative samples to fit a calibrator reliably."""

    def __init__(self, n_pos: int, n_neg: int, min_pos: int, min_neg: int, context: str = ""):
        self.n_pos = n_pos
        self.n_neg = n_neg
        self.min_pos = min_pos
        self.min_neg = min_neg
        self.context = context
        where = f" [{context}]" if context else ""
        super().__init__(
            f"Insufficient calibration data{where}: {n_pos} positives (need >= {min_pos}), "
            f"{n_neg} negatives (need >= {min_neg})."
        )


class LeakageError(OVDCalibError):
    """Calibration and test sets share images."""


class NotFittedError(OVDCalibError):
    """A calibrator was used before being fitted."""
