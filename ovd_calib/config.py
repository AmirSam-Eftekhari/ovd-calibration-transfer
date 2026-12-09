"""YAML experiment configuration with strict validation.

Unknown keys are rejected (typos must not silently fall back to defaults).
Relative data paths are resolved against the directory containing the config
file, so a run does not depend on the current working directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .errors import ConfigError


def _section(cls, raw: Any, name: str):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"config section '{name}' must be a mapping")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in section '{name}': {unknown}; allowed: {sorted(allowed)}")
    try:
        return cls(**raw)
    except TypeError as e:  # missing required keys
        raise ConfigError(f"section '{name}': {e}") from e


def _type_check(value, types, name):
    if isinstance(value, bool) and bool not in (types if isinstance(types, tuple) else (types,)):
        raise ConfigError(f"{name} must be {types}, got bool")
    if not isinstance(value, types):
        raise ConfigError(f"{name} must be of type {types}, got {type(value).__name__} ({value!r})")


@dataclass
class DataConfig:
    ground_truth: str
    prompts: str
    detections: str
    contrasts: Optional[str] = None


@dataclass
class MatchingConfig:
    iou_threshold: float = 0.5
    duplicate_policy: str = "negative"
    min_score: float = 0.0
    # Per (prompt set, image, category) top-k; null disables the cap.
    max_dets_per_image_category: Optional[int] = None


@dataclass
class SplitConfig:
    calibration_fraction: float = 0.5
    method: str = "random"


@dataclass
class CalibrationConfig:
    methods: List[str] = field(default_factory=lambda: ["platt", "isotonic"])
    granularity: str = "global"
    min_positives: int = 20
    min_negatives: int = 20
    platt_target_smoothing: bool = True
    platt_min_slope: float = 1e-3
    on_insufficient: str = "skip"
    include_pooled_others: bool = True


EXPERIMENT_MODES = ("contrasts", "prompt_sets")


@dataclass
class ExperimentModeConfig:
    # "contrasts": main lexical-sensitivity analysis on isolated one-category contrasts.
    # "prompt_sets": exploratory all-pairs transfer between whole prompt sets.
    mode: str = "contrasts"
    include_relations: List[str] = field(default_factory=lambda: ["synonym"])
    # If set, the detections file must have been produced in exactly this inference mode.
    inference_mode: Optional[str] = None


@dataclass
class EvaluationConfig:
    n_bins: int = 15
    prompts: Optional[List[str]] = None


@dataclass
class BootstrapConfig:
    n_replicates: int = 1000
    confidence_level: float = 0.95
    resample_calibration: bool = True


@dataclass
class ExperimentConfig:
    seed: int
    data: DataConfig
    output_dir: str
    experiment: ExperimentModeConfig
    matching: MatchingConfig
    split: SplitConfig
    calibration: CalibrationConfig
    evaluation: EvaluationConfig
    bootstrap: BootstrapConfig
    config_path: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def resolve(self, p: str) -> Path:
        path = Path(p)
        if not path.is_absolute() and self.config_path:
            path = Path(self.config_path).parent / path
        return path.resolve()


TOP_LEVEL = {"seed", "data", "output_dir", "experiment", "matching", "split", "calibration", "evaluation", "bootstrap"}


def parse_config(raw: Dict[str, Any], config_path: Optional[str] = None) -> ExperimentConfig:
    if not isinstance(raw, dict):
        raise ConfigError("config must be a YAML mapping")
    unknown = sorted(set(raw) - TOP_LEVEL)
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {unknown}; allowed: {sorted(TOP_LEVEL)}")
    for req in ("seed", "data", "output_dir"):
        if req not in raw:
            raise ConfigError(f"missing required top-level key '{req}'")
    _type_check(raw["seed"], int, "seed")
    if raw["seed"] < 0:
        raise ConfigError("seed must be a non-negative integer")
    _type_check(raw["output_dir"], str, "output_dir")

    cfg = ExperimentConfig(
        seed=raw["seed"],
        data=_section(DataConfig, raw["data"], "data"),
        output_dir=raw["output_dir"],
        experiment=_section(ExperimentModeConfig, raw.get("experiment"), "experiment"),
        matching=_section(MatchingConfig, raw.get("matching"), "matching"),
        split=_section(SplitConfig, raw.get("split"), "split"),
        calibration=_section(CalibrationConfig, raw.get("calibration"), "calibration"),
        evaluation=_section(EvaluationConfig, raw.get("evaluation"), "evaluation"),
        bootstrap=_section(BootstrapConfig, raw.get("bootstrap"), "bootstrap"),
        config_path=str(config_path) if config_path else None,
        raw=raw,
    )
    m, c, e, b = cfg.matching, cfg.calibration, cfg.evaluation, cfg.bootstrap
    for k in ("ground_truth", "prompts", "detections"):
        _type_check(getattr(cfg.data, k), str, f"data.{k}")
    _type_check(m.iou_threshold, (int, float), "matching.iou_threshold")
    _type_check(m.min_score, (int, float), "matching.min_score")
    if m.max_dets_per_image_category is not None:
        _type_check(m.max_dets_per_image_category, int, "matching.max_dets_per_image_category")
        if m.max_dets_per_image_category < 1:
            raise ConfigError("matching.max_dets_per_image_category must be >= 1 or null (no cap)")
    if cfg.data.contrasts is not None:
        _type_check(cfg.data.contrasts, str, "data.contrasts")
    x = cfg.experiment
    if x.mode not in EXPERIMENT_MODES:
        raise ConfigError(f"experiment.mode must be one of {list(EXPERIMENT_MODES)}, got {x.mode!r}")
    if x.mode == "contrasts" and cfg.data.contrasts is None:
        raise ConfigError("experiment.mode 'contrasts' requires data.contrasts (contrast manifest path)")
    from .contrasts import RELATIONS
    if (not isinstance(x.include_relations, list) or not x.include_relations
            or any(r not in RELATIONS for r in x.include_relations)):
        raise ConfigError(f"experiment.include_relations must be a non-empty list from {list(RELATIONS)}")
    from .provenance import KNOWN_MODES
    if x.inference_mode is not None and x.inference_mode not in KNOWN_MODES:
        raise ConfigError(f"experiment.inference_mode must be null or one of {list(KNOWN_MODES)}, "
                          f"got {x.inference_mode!r}")
    _type_check(c.platt_min_slope, (int, float), "calibration.platt_min_slope")
    if not c.platt_min_slope > 0:
        raise ConfigError("calibration.platt_min_slope must be > 0")
    _type_check(cfg.split.calibration_fraction, (int, float), "split.calibration_fraction")
    _type_check(cfg.split.method, str, "split.method")
    if cfg.split.method not in ("random", "multilabel_stratified"):
        raise ConfigError(
            "split.method must be 'random' or 'multilabel_stratified'")
    if cfg.split.method == "multilabel_stratified" and x.mode != "contrasts":
        raise ConfigError(
            "multilabel_stratified splitting currently requires experiment.mode='contrasts'")
    if not isinstance(c.methods, list):
        raise ConfigError("calibration.methods must be a list")
    for k in ("min_positives", "min_negatives"):
        _type_check(getattr(c, k), int, f"calibration.{k}")
        if getattr(c, k) < 1:
            raise ConfigError(f"calibration.{k} must be >= 1")
    for k in ("platt_target_smoothing", "include_pooled_others"):
        _type_check(getattr(c, k), bool, f"calibration.{k}")
    _type_check(e.n_bins, int, "evaluation.n_bins")
    if e.prompts is not None and (not isinstance(e.prompts, list) or not all(isinstance(p, str) for p in e.prompts)):
        raise ConfigError("evaluation.prompts must be null or a list of prompt set ids")
    _type_check(b.n_replicates, int, "bootstrap.n_replicates")
    _type_check(b.confidence_level, float, "bootstrap.confidence_level")
    _type_check(b.resample_calibration, bool, "bootstrap.resample_calibration")
    # Remaining range checks happen in matching/splits/TransferSettings.validate().
    return cfg


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    return parse_config(raw, config_path=str(path))
