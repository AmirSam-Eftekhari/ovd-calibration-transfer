import numpy as np

from .calibrators import safe_logit


def adjust_platt_intercept(model, source_labels, target_labels):
    """
    Label-shift sensitivity adjustment using empirical
    detection-level prevalence from source and target calibration sets.
    """
    source_labels = np.asarray(source_labels, dtype=np.float64).reshape(-1)
    target_labels = np.asarray(target_labels, dtype=np.float64).reshape(-1)

    if source_labels.size == 0 or target_labels.size == 0:
        raise ValueError("Calibration labels cannot be empty.")

    if not np.all(np.isin(source_labels, [0.0, 1.0])):
        raise ValueError("Source labels must be binary.")

    if not np.all(np.isin(target_labels, [0.0, 1.0])):
        raise ValueError("Target labels must be binary.")

    eps = 1e-12
    pi_source = float(np.clip(source_labels.mean(), eps, 1.0 - eps))
    pi_target = float(np.clip(target_labels.mean(), eps, 1.0 - eps))

    adjusted = type(model)(
        min_positives=model.min_positives,
        min_negatives=model.min_negatives,
        target_smoothing=model.target_smoothing,
        min_slope=model.min_slope,
    )

    adjusted.a = model.a
    adjusted.b = (
        model.b
        + float(safe_logit(np.array([pi_target]))[0])
        - float(safe_logit(np.array([pi_source]))[0])
    )

    adjusted._fitted = True
    adjusted.converged = model.converged
    adjusted.at_lower_bound = model.at_lower_bound

    return adjusted
