"""Cross-prompt calibration transfer experiment.

For each *target* prompt set t and calibration method m, test-set calibration
on t's detections is measured under these conditions:

* ``uncalibrated`` – raw detector scores.
* ``oracle``       – calibrator fitted on t's own calibration images (same-prompt
                     upper reference).
* ``cross``        – calibrator fitted on another prompt set s's calibration
                     images (one row per source s != t).
* ``pooled_others``– (optional) calibrator fitted on the union of calibration
                     detections of all s != t (leave-target-prompt-out).

Calibrators are always fitted on calibration-split images and evaluated on
test-split images (shared split; see :mod:`splits`). Transfer gaps are paired
differences ``metric(cross) - metric(oracle)`` computed within each bootstrap
replicate on the same resampled images.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .bootstrap import ClusterIndex, percentile_ci, resample_positions
from .calibrators import BaseCalibrator, make_calibrator
from .detection_metrics import detection_summary
from .errors import ConfigError, InsufficientCalibrationData, ValidationError
from .matching import MatchResult
from .metrics import METRICS, all_metrics
from .splits import ImageSplit, assert_disjoint

UNCALIBRATED = "uncalibrated"
ORACLE = "oracle"
CROSS = "cross"
POOLED = "pooled_others"
# Platt scaling is the primary calibration method; isotonic is a secondary analysis.
ROLES = {"none": "baseline", "platt": "primary", "isotonic": "secondary"}


# --------------------------------------------------------------------------- #
# Calibration model (global or per-category)
# --------------------------------------------------------------------------- #
class CalibrationModel:
    """One calibrator for all categories (``global``) or one per category."""

    def __init__(self, method: str, granularity: str, categories: Sequence[int], cal_kwargs: Dict):
        if granularity not in ("global", "per_category"):
            raise ConfigError(f"granularity must be 'global' or 'per_category', got {granularity!r}")
        self.method = method
        self.granularity = granularity
        self.categories = list(categories)
        self.cal_kwargs = dict(cal_kwargs)
        self.calibrators: Dict[Optional[int], BaseCalibrator] = {}

    def fit(self, scores: np.ndarray, labels: np.ndarray, cats: np.ndarray, context: str) -> "CalibrationModel":
        if self.granularity == "global":
            self.calibrators[None] = make_calibrator(self.method, **self.cal_kwargs).fit(
                scores, labels, context=context
            )
        else:
            problems = []
            for c in self.categories:
                m = cats == c
                try:
                    self.calibrators[c] = make_calibrator(self.method, **self.cal_kwargs).fit(
                        scores[m], labels[m], context=f"{context}, category {c}"
                    )
                except InsufficientCalibrationData as e:
                    problems.append(e)
            if problems:
                # Report the first failure but keep the totals informative.
                first = problems[0]
                raise InsufficientCalibrationData(
                    first.n_pos, first.n_neg, first.min_pos, first.min_neg,
                    f"{len(problems)} of {len(self.categories)} categories under-populated; first: {first.context}",
                )
        return self

    def predict(self, scores: np.ndarray, cats: np.ndarray) -> np.ndarray:
        if self.granularity == "global":
            return self.calibrators[None].predict(scores)
        out = np.empty(len(scores), dtype=np.float64)
        for c in np.unique(cats):
            if c not in self.calibrators:
                raise ValidationError(f"no calibrator fitted for category {c}")
            m = cats == c
            out[m] = self.calibrators[c].predict(scores[m])
        return out

    def params(self) -> Dict:
        return {str(k if k is not None else "all"): v.params() for k, v in self.calibrators.items()}


# --------------------------------------------------------------------------- #
# Settings and results
# --------------------------------------------------------------------------- #
@dataclass
class TransferSettings:
    methods: List[str]
    granularity: str = "global"
    min_positives: int = 20
    min_negatives: int = 20
    platt_target_smoothing: bool = True
    platt_min_slope: float = 1e-3
    on_insufficient: str = "skip"  # "skip" | "error"
    include_pooled_others: bool = True
    n_bins: int = 15
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    resample_calibration: bool = True

    def validate(self) -> None:
        if not self.methods:
            raise ConfigError("at least one calibration method is required")
        for m in self.methods:
            if m not in ("platt", "isotonic"):
                raise ConfigError(f"calibration method must be 'platt' or 'isotonic', got {m!r}")
        if len(set(self.methods)) != len(self.methods):
            raise ConfigError("duplicate calibration methods")
        if self.on_insufficient not in ("skip", "error"):
            raise ConfigError("on_insufficient must be 'skip' or 'error'")
        if self.n_bootstrap < 0:
            raise ConfigError("n_bootstrap must be >= 0")
        if not (0.5 <= self.confidence_level < 1.0):
            raise ConfigError("confidence_level must be in [0.5, 1)")
        if self.n_bins < 2:
            raise ConfigError("n_bins must be >= 2")
        if not (self.platt_min_slope > 0):
            raise ConfigError("platt_min_slope must be > 0 (strictly increasing Platt mapping)")

    def cal_kwargs(self) -> Dict:
        return {
            "min_positives": self.min_positives,
            "min_negatives": self.min_negatives,
            "target_smoothing": self.platt_target_smoothing,
            "min_slope": self.platt_min_slope,
        }


@dataclass
class TransferResults:
    metrics: pd.DataFrame
    gaps: pd.DataFrame
    detection: pd.DataFrame
    skipped: List[Dict] = field(default_factory=list)
    calibrator_params: Dict = field(default_factory=dict)
    population: pd.DataFrame = field(default_factory=pd.DataFrame)
    bootstrap_replicates: pd.DataFrame = field(default_factory=pd.DataFrame)


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #
@dataclass
class _PromptData:
    scores: np.ndarray
    labels: np.ndarray
    cats: np.ndarray
    index: ClusterIndex


def _prompt_data(df: pd.DataFrame, image_ids: np.ndarray) -> _PromptData:
    return _PromptData(
        scores=df["score"].to_numpy(np.float64),
        labels=df["label"].to_numpy(np.float64),
        cats=df["category_id"].to_numpy(np.int64),
        index=ClusterIndex.build(df["image_id"].to_numpy(np.int64), image_ids),
    )


def _conditions(prompts: Sequence[str], include_pooled: bool) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """(target, condition, source prompts) triples; sources empty for uncalibrated."""
    out = []
    for t in prompts:
        out.append((t, UNCALIBRATED, ()))
        out.append((t, ORACLE, (t,)))
        for s in prompts:
            if s != t:
                out.append((t, CROSS, (s,)))
        if include_pooled and len(prompts) > 2:
            out.append((t, POOLED, tuple(s for s in prompts if s != t)))
    return out


def _source_label(cond: str, sources: Tuple[str, ...]) -> str:
    if cond == UNCALIBRATED:
        return "-"
    if cond == POOLED:
        return "+".join(sources)
    return sources[0]


def run_transfer_experiment(
    match: MatchResult,
    split: ImageSplit,
    prompts: Sequence[str],
    categories: Sequence[int],
    settings: TransferSettings,
    seed: int,
) -> TransferResults:
    settings.validate()
    assert_disjoint(split.calibration, split.test)
    if len(prompts) < 2:
        raise ConfigError("cross-prompt transfer needs at least 2 prompt sets")

    det = match.detections
    cal_det = det[det["in_calibration"]]
    unknown = set(cal_det["image_id"]) - set(split.calibration) - set(split.test)
    if unknown:
        raise ValidationError(f"detections on images outside the split: {sorted(unknown)[:5]}")

    cal_data: Dict[str, _PromptData] = {}
    test_data: Dict[str, _PromptData] = {}
    population_rows = []
    for p in prompts:
        dp = cal_det[cal_det["prompt_id"] == p]
        dc = dp[dp["image_id"].isin(split.calibration)]
        dt = dp[dp["image_id"].isin(split.test)]
        cal_data[p] = _prompt_data(dc, split.calibration)
        test_data[p] = _prompt_data(dt, split.test)
        for name, d in (("calibration", dc), ("test", dt)):
            population_rows.append({
                "prompt_id": p, "split": name, "n_detections": int(len(d)),
                "n_positive": int(d["label"].sum()), "n_negative": int((d["label"] == 0).sum()),
                "n_images": int(len(split.calibration if name == "calibration" else split.test)),
            })
        if len(dt) < settings.n_bins:
            raise ValidationError(
                f"prompt {p!r}: only {len(dt)} test detections, fewer than n_bins={settings.n_bins}; "
                "adaptive ECE is undefined. Use more images or fewer bins."
            )

    conditions = _conditions(prompts, settings.include_pooled_others)
    ck = settings.cal_kwargs()
    skipped: List[Dict] = []
    skipped_keys = set()
    params: Dict = {}

    def fit_models(cal_positions: Optional[Dict[str, np.ndarray]], record: bool):
        """Fit one model per (method, source tuple). Returns dict; None on failure."""
        models: Dict[Tuple[str, Tuple[str, ...]], Optional[CalibrationModel]] = {}
        source_sets = sorted({srcs for _, c, srcs in conditions if c != UNCALIBRATED})
        for m in settings.methods:
            for srcs in source_sets:
                if not record and (m, srcs) in skipped_keys:
                    # Skipped at the point estimate -> skipped in every replicate too.
                    models[(m, srcs)] = None
                    continue
                parts = []
                for s in srcs:
                    d = cal_data[s]
                    idx = (np.arange(len(d.scores)) if cal_positions is None
                           else d.index.gather(cal_positions[s]))
                    parts.append((d.scores[idx], d.labels[idx], d.cats[idx]))
                sc = np.concatenate([x[0] for x in parts])
                lb = np.concatenate([x[1] for x in parts])
                ct = np.concatenate([x[2] for x in parts])
                ctx = f"method={m}, source={'+'.join(srcs)}"
                try:
                    models[(m, srcs)] = CalibrationModel(m, settings.granularity, categories, ck).fit(
                        sc, lb, ct, context=ctx
                    )
                    if record:
                        params[f"{m}|{'+'.join(srcs)}"] = models[(m, srcs)].params()
                except InsufficientCalibrationData as e:
                    if record:
                        if settings.on_insufficient == "error":
                            raise
                        skipped.append({"method": m, "source": "+".join(srcs), "reason": str(e)})
                        skipped_keys.add((m, srcs))
                    models[(m, srcs)] = None
        return models

    # Condition keys: (target, condition, method, source_label)
    keys: List[Tuple[str, str, str, str, Tuple[str, ...]]] = []
    for t, c, srcs in conditions:
        if c == UNCALIBRATED:
            keys.append((t, c, "none", "-", srcs))
        else:
            for m in settings.methods:
                keys.append((t, c, m, _source_label(c, srcs), srcs))

    def evaluate(models, test_positions: Optional[Dict[str, np.ndarray]]):
        """Metrics for every key; NaN where a model is missing or a metric undefined."""
        vals = np.full((len(keys), len(METRICS)), np.nan)
        cache: Dict[Tuple[str, str, Tuple[str, ...]], np.ndarray] = {}
        for k, (t, c, m, _, srcs) in enumerate(keys):
            d = test_data[t]
            idx = np.arange(len(d.scores)) if test_positions is None else d.index.gather(test_positions[t])
            if c == UNCALIBRATED:
                p = d.scores
            else:
                model = models.get((m, srcs))
                if model is None:
                    continue
                ck_ = (t, m, srcs)
                if ck_ not in cache:
                    cache[ck_] = model.predict(d.scores, d.cats)
                p = cache[ck_]
            if len(idx) < settings.n_bins:
                continue
            res = all_metrics(p[idx], d.labels[idx], settings.n_bins)
            vals[k] = [res[name] for name in METRICS]
        return vals

    # Point estimates (no resampling).
    point_models = fit_models(None, record=True)
    point = evaluate(point_models, None)

    # Bootstrap.
    rng = np.random.default_rng(seed)
    n_cal_imgs, n_test_imgs = len(split.calibration), len(split.test)
    reps = np.full((settings.n_bootstrap, len(keys), len(METRICS)), np.nan)
    for b in range(settings.n_bootstrap):
        # Same resampled image positions for all prompts (paired across prompts,
        # because the split is shared and ClusterIndex uses the same image order).
        test_pos = resample_positions(rng, n_test_imgs)
        if settings.resample_calibration:
            cal_pos = resample_positions(rng, n_cal_imgs)
            models = fit_models({p: cal_pos for p in prompts}, record=False)
        else:
            models = point_models
        reps[b] = evaluate(models, {p: test_pos for p in prompts})

    # Assemble metric table.
    rows = []
    for k, (t, c, m, src, srcs) in enumerate(keys):
        skip = (m, srcs) in skipped_keys
        for j, name in enumerate(METRICS):
            ci = percentile_ci(reps[:, k, j], point[k, j], settings.confidence_level)
            rows.append({
                "target_prompt": t, "condition": c, "method": m, "analysis_role": ROLES[m],
                "source_prompt": src, "metric": name, **ci, "n_bootstrap": settings.n_bootstrap,
                "status": "skipped_insufficient_data" if skip else "ok",
                "n_test_detections": int(len(test_data[t].scores)),
            })
    metrics_df = pd.DataFrame(rows)

    # Paired gaps vs oracle and vs uncalibrated.
    key_pos = {(t, c, m, src): k for k, (t, c, m, src, _) in enumerate(keys)}
    gap_rows = []
    replicate_rows = []
    for k, (t, c, m, src, srcs) in enumerate(keys):
        if c not in (CROSS, POOLED):
            continue
        refs = [("oracle", key_pos.get((t, ORACLE, m, t))), ("uncalibrated", key_pos.get((t, UNCALIBRATED, "none", "-")))]
        for ref_name, r in refs:
            for j, name in enumerate(METRICS):
                diff_point = point[k, j] - point[r, j]
                diff_reps = reps[:, k, j] - reps[:, r, j]
                ci = percentile_ci(diff_reps, diff_point, settings.confidence_level)
                for replicate, difference in enumerate(diff_reps):
                    replicate_rows.append({
                        "target_prompt": t,
                        "condition": c,
                        "method": m,
                        "analysis_role": ROLES[m],
                        "source_prompt": src,
                        "reference": ref_name,
                        "metric": name,
                        "replicate": replicate,
                        "difference": float(difference),
                    })
                gap_rows.append({
                    "target_prompt": t, "condition": c, "method": m, "analysis_role": ROLES[m],
                    "source_prompt": src, "reference": ref_name, "metric": name, **ci,
                })
    gaps_df = pd.DataFrame(gap_rows)

    # Detection metrics (recall / AP) on test images — separate from calibration.
    det_rows = []
    for t in prompts:
        dt_all = det[det["prompt_id"] == t].copy()
        base = detection_summary(dt_all, match.gt_stats, t, split.test)
        det_rows.append({"target_prompt": t, "condition": UNCALIBRATED, "method": "none", "source_prompt": "-", **base})
        for (tt, c, m, src, srcs) in keys:
            if tt != t or c == UNCALIBRATED:
                continue
            model = point_models.get((m, srcs))
            if model is None:
                continue
            dt_all["calibrated"] = model.predict(dt_all["score"].to_numpy(), dt_all["category_id"].to_numpy())
            s = detection_summary(dt_all, match.gt_stats, t, split.test, score_col="calibrated")
            det_rows.append({"target_prompt": t, "condition": c, "method": m, "source_prompt": src, **s})
    detection_df = pd.DataFrame(det_rows)

    return TransferResults(
        metrics=metrics_df, gaps=gaps_df, detection=detection_df, skipped=skipped,
        calibrator_params=params,
        population=pd.DataFrame(population_rows),
        bootstrap_replicates=pd.DataFrame(replicate_rows),
    )
