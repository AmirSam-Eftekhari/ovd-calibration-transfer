"""End-to-end run: load -> validate -> match -> split -> transfer -> write outputs.

Two experiment modes (``experiment.mode``):

* ``contrasts`` (main analysis): for every included isolated contrast
  (one category prompt changed, see :mod:`contrasts`), calibration transfer
  between the canonical and alternate prompt sets is evaluated **on the target
  category's detections only**, in both directions. Non-target categories are
  reported only as a spill-over check on detection quality (the detector may
  re-assign boxes when one query text changes).
* ``prompt_sets`` (exploratory): all-pairs transfer between whole prompt sets
  over all categories. Prompt sets may differ in many categories at once, so
  this mode does not isolate a single lexical change.
"""

from __future__ import annotations

import json
import platform
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import __version__
from .config import ExperimentConfig
from .contrasts import load_contrasts
from .detection_metrics import detection_summary
from .errors import ConfigError, ValidationError
from .io import load_detections, load_ground_truth, load_prompt_sets, require_prompts, sha256_file
from .matching import MatchResult, match_detections
from .provenance import check_provenance
from .splits import split_images
from .transfer import TransferResults, TransferSettings, run_transfer_experiment


def _versions() -> Dict[str, str]:
    import scipy
    import sklearn
    import yaml

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ovd_calib": __version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "pyyaml": yaml.__version__,
    }


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def restrict_match(match: MatchResult, prompts: Sequence[str], categories: Optional[Sequence[int]] = None) -> MatchResult:
    """Subset of a MatchResult to some prompt sets and (optionally) categories."""
    d = match.detections[match.detections["prompt_id"].isin(prompts)]
    g = match.gt_stats[match.gt_stats["prompt_id"].isin(prompts)]
    if categories is not None:
        d = d[d["category_id"].isin(categories)]
        g = g[g["category_id"].isin(categories)]
    return MatchResult(detections=d.reset_index(drop=True), gt_stats=g.reset_index(drop=True),
                       filter_summary=match.filter_summary)


def _settings(cfg: ExperimentConfig) -> TransferSettings:
    c, b = cfg.calibration, cfg.bootstrap
    return TransferSettings(
        methods=list(c.methods), granularity=c.granularity,
        min_positives=c.min_positives, min_negatives=c.min_negatives,
        platt_target_smoothing=c.platt_target_smoothing, platt_min_slope=float(c.platt_min_slope),
        on_insufficient=c.on_insufficient, include_pooled_others=c.include_pooled_others,
        n_bins=cfg.evaluation.n_bins, n_bootstrap=b.n_replicates,
        confidence_level=float(b.confidence_level), resample_calibration=b.resample_calibration,
    )


def _derived_seed(seed: int, key: str) -> int:
    """Independent, order-free RNG stream per analysis unit."""
    return int(np.random.SeedSequence([seed, 1, zlib.crc32(key.encode("utf-8"))]).generate_state(1)[0])


def _prefix(df: pd.DataFrame, cols: Dict) -> pd.DataFrame:
    df = df.copy()
    for i, (k, v) in enumerate(cols.items()):
        df.insert(i, k, v)
    return df


def _run_contrasts(cfg, gt, prompt_sets, dets, match, split, settings, manifest_extra, contrasts) -> TransferResults:
    include = set(cfg.experiment.include_relations)
    included = [c for c in contrasts if c.relation in include]
    excluded = [c for c in contrasts if c.relation not in include]
    manifest_extra["contrasts"] = {
        "include_relations": sorted(include),
        "included": [c.to_dict() for c in included],
        "excluded_by_relation": [c.to_dict() for c in excluded],
    }
    if not included:
        raise ConfigError(
            f"no contrast has a relation in experiment.include_relations={sorted(include)}; "
            f"relations present: {sorted({c.relation for c in contrasts})}"
        )
    for c in included:
        require_prompts(dets.prompt_ids, [c.canonical_prompt_set, c.alternate_prompt_set],
                        f"contrast {c.contrast_id!r}")

    parts: Dict[str, List[pd.DataFrame]] = {"metrics": [], "gaps": [], "detection": [], "population": []}
    skipped, params = [], {}
    for c in included:
        prompts = [c.canonical_prompt_set, c.alternate_prompt_set]
        tag = {"contrast_id": c.contrast_id, "target_category_id": c.target_category_id, "relation": c.relation}
        sub = restrict_match(match, prompts, [c.target_category_id])
        try:
            res = run_transfer_experiment(sub, split, prompts, [c.target_category_id], settings,
                                          seed=_derived_seed(cfg.seed, c.contrast_id))
        except ValidationError as e:
            if settings.on_insufficient == "error":
                raise ValidationError(f"contrast {c.contrast_id!r}: {e}") from e
            skipped.append({**tag, "method": "all", "source": "all", "reason": str(e)})
            continue
        parts["metrics"].append(_prefix(res.metrics, tag))
        parts["gaps"].append(_prefix(res.gaps, tag))
        parts["population"].append(_prefix(res.population, tag))
        parts["detection"].append(_prefix(res.detection.assign(category_scope="target"), tag))
        # Spill-over check: non-target categories, raw scores, both prompt sets.
        non_target = [k for k in gt.categories if k != c.target_category_id]
        spill = restrict_match(match, prompts, non_target)
        for p in prompts:
            s = detection_summary(spill.detections, spill.gt_stats, p, split.test)
            parts["detection"].append(pd.DataFrame([{
                **tag, "target_prompt": p, "condition": "uncalibrated", "method": "none",
                "source_prompt": "-", **s, "category_scope": "non_target_spillover_check"}]))
        skipped += [{**tag, **s_} for s_ in res.skipped]
        params[c.contrast_id] = res.calibrator_params
    if not parts["metrics"]:
        raise ValidationError("every included contrast was skipped; see the reasons above / in skipped.json: "
                              + "; ".join(s["reason"] for s in skipped))
    return TransferResults(
        metrics=pd.concat(parts["metrics"], ignore_index=True),
        gaps=pd.concat(parts["gaps"], ignore_index=True),
        detection=pd.concat(parts["detection"], ignore_index=True),
        population=pd.concat(parts["population"], ignore_index=True),
        skipped=skipped, calibrator_params=params,
    )



def _run_sqlite_contrasts_pipeline(cfg: ExperimentConfig) -> TransferResults:
    """Process SQLite contrast experiments one prompt pair at a time."""
    from .sqlite_store import SQLiteDetectionStore
    from .matching import ALL_STATUSES

    gt_path = cfg.resolve(cfg.data.ground_truth)
    pr_path = cfg.resolve(cfg.data.prompts)
    det_path = cfg.resolve(cfg.data.detections)
    out = cfg.resolve(cfg.output_dir)

    gt = load_ground_truth(gt_path)
    prompt_sets = load_prompt_sets(pr_path, gt.categories)

    with SQLiteDetectionStore(det_path) as store:
        meta = store.get_meta()

    all_prompt_ids = list(meta.get("prompt_ids", []))
    image_ids = np.asarray(sorted(meta.get("image_ids", [])), dtype=np.int64)

    if not all_prompt_ids or image_ids.size == 0:
        raise ValidationError("SQLite metadata must contain non-empty image_ids and prompt_ids.")

    check_provenance(
        meta, gt, prompt_sets, all_prompt_ids, cfg.experiment.inference_mode
    )

    contrasts = load_contrasts(
        cfg.resolve(cfg.data.contrasts), prompt_sets, gt.categories
    )
    include = set(cfg.experiment.include_relations)
    included = [c for c in contrasts if c.relation in include]
    excluded = [c for c in contrasts if c.relation not in include]

    if not included:
        raise ConfigError(
            f"no contrast has a relation in experiment.include_relations={sorted(include)}; "
            f"relations present: {sorted({c.relation for c in contrasts})}"
        )

    for c in included:
        require_prompts(
            all_prompt_ids,
            [c.canonical_prompt_set, c.alternate_prompt_set],
            f"contrast {c.contrast_id!r}",
        )

    target_categories = sorted({c.target_category_id for c in included})

    if cfg.split.method == "multilabel_stratified":
        available_ids = sorted(int(x) for x in image_ids)
        available_annotations = gt.annotations.loc[
            gt.annotations["image_id"].isin(available_ids)
        ]
        split = split_images(
            available_ids,
            float(cfg.split.calibration_fraction),
            seed=cfg.seed,
            method="multilabel_stratified",
            annotations=available_annotations,
            stratify_categories=target_categories,
        )
    else:
        split = split_images(
            image_ids,
            float(cfg.split.calibration_fraction),
            seed=cfg.seed,
            method=cfg.split.method,
        )

    split_image_ids = set(split.calibration) | set(split.test)
    split_prevalence = {}

    for category_id in target_categories:
        positive_ids = set(
            gt.annotations.loc[
                (gt.annotations["category_id"] == category_id)
                & (gt.annotations["iscrowd"] == 0)
                & (gt.annotations["image_id"].isin(split_image_ids)),
                "image_id",
            ].astype(int)
        )
        cal_positive = len(positive_ids.intersection(set(split.calibration)))
        test_positive = len(positive_ids.intersection(set(split.test)))
        split_prevalence[str(category_id)] = {
            "category_name": gt.categories[category_id],
            "positive_images_total": len(positive_ids),
            "positive_images_calibration": cal_positive,
            "positive_images_test": test_positive,
            "prevalence_total": len(positive_ids) / len(split_image_ids),
            "prevalence_calibration": cal_positive / len(split.calibration),
            "prevalence_test": test_positive / len(split.test),
        }

    settings = _settings(cfg)
    manifest_extra: Dict = {
        "experiment_mode": cfg.experiment.mode,
        "inference_mode": meta["inference_mode"],
        "contrasts": {
            "include_relations": sorted(include),
            "included": [c.to_dict() for c in included],
            "excluded_by_relation": [c.to_dict() for c in excluded],
        },
        "split": {
            "method": cfg.split.method,
            "seed": cfg.seed,
            "calibration_fraction": float(cfg.split.calibration_fraction),
            "n_calibration_images": int(len(split.calibration)),
            "n_test_images": int(len(split.test)),
            "stratification_categories": target_categories,
            "category_prevalence": split_prevalence,
        },
    }

    parts: Dict[str, List[pd.DataFrame]] = {
        "metrics": [], "gaps": [], "detection": [], "population": [],
        "bootstrap_replicates": [],
    }
    skipped, params = [], {}
    processed_prompts = set()
    prompt_filter_stats = {}
    status_totals = {status: 0 for status in ALL_STATUSES}
    filter_totals = {
        "n_input_detections": 0,
        "n_removed_min_score": 0,
        "n_removed_cap": 0,
        "n_retained_detections": 0,
    }
    filter_template = None

    out.mkdir(parents=True, exist_ok=True)
    temp_csv = out / ".matched_detections.csv.tmp"
    final_csv = out / "matched_detections.csv"
    if temp_csv.exists():
        temp_csv.unlink()

    def process_prompt_pair(prompts):
        nonlocal filter_template

        dets = load_detections(
            det_path, gt, prompt_sets, prompt_ids=prompts
        )
        match = match_detections(
            gt,
            dets,
            iou_threshold=float(cfg.matching.iou_threshold),
            duplicate_policy=cfg.matching.duplicate_policy,
            min_score=float(cfg.matching.min_score),
            max_dets_per_image_category=cfg.matching.max_dets_per_image_category,
        )

        if filter_template is None:
            filter_template = {
                k: v for k, v in match.filter_summary.items()
                if k != "per_prompt_set" and not k.startswith("n_")
            }

        # Persist and count each prompt exactly once, including shared prompts.
        for prompt_id in prompts:
            if prompt_id in processed_prompts:
                continue

            processed_prompts.add(prompt_id)
            prompt_filter_stats[prompt_id] = dict(
                match.filter_summary["per_prompt_set"][prompt_id]
            )

            prompt_stat_keys = {
                "n_input_detections": "n_input",
                "n_removed_min_score": "n_removed_min_score",
                "n_removed_cap": "n_removed_cap",
                "n_retained_detections": "n_retained",
            }
            for total_key, prompt_key in prompt_stat_keys.items():
                filter_totals[total_key] += int(
                    prompt_filter_stats[prompt_id].get(prompt_key, 0)
                )

            prompt_rows = match.detections.loc[
                match.detections["prompt_id"] == prompt_id
            ]
            counts = prompt_rows["status"].value_counts()
            for status in ALL_STATUSES:
                status_totals[status] += int(counts.get(status, 0))

            prompt_rows.to_csv(
                temp_csv,
                mode="a",
                header=not temp_csv.exists(),
                index=False,
            )

        return match

    try:
        for c in included:
            prompts = [c.canonical_prompt_set, c.alternate_prompt_set]
            tag = {
                "contrast_id": c.contrast_id,
                "target_category_id": c.target_category_id,
                "relation": c.relation,
            }

            match = process_prompt_pair(prompts)

            sub = restrict_match(match, prompts, [c.target_category_id])
            try:
                res = run_transfer_experiment(
                    sub,
                    split,
                    prompts,
                    [c.target_category_id],
                    settings,
                    seed=_derived_seed(cfg.seed, c.contrast_id),
                )
            except ValidationError as exc:
                if settings.on_insufficient == "error":
                    raise ValidationError(
                        f"contrast {c.contrast_id!r}: {exc}"
                    ) from exc
                skipped.append({
                    **tag,
                    "method": "all",
                    "source": "all",
                    "reason": str(exc),
                })
                continue

            parts["metrics"].append(_prefix(res.metrics, tag))
            parts["gaps"].append(_prefix(res.gaps, tag))
            parts["population"].append(_prefix(res.population, tag))
            parts["bootstrap_replicates"].append(
                _prefix(res.bootstrap_replicates, tag)
            )
            parts["detection"].append(
                _prefix(res.detection.assign(category_scope="target"), tag)
            )

            non_target = [
                category_id for category_id in gt.categories
                if category_id != c.target_category_id
            ]
            spill = restrict_match(match, prompts, non_target)

            for prompt_id in prompts:
                summary = detection_summary(
                    spill.detections,
                    spill.gt_stats,
                    prompt_id,
                    split.test,
                )
                parts["detection"].append(pd.DataFrame([{
                    **tag,
                    "target_prompt": prompt_id,
                    "condition": "uncalibrated",
                    "method": "none",
                    "source_prompt": "-",
                    **summary,
                    "category_scope": "non_target_spillover_check",
                }]))

            skipped += [{**tag, **item} for item in res.skipped]
            params[c.contrast_id] = res.calibrator_params

        # Preserve detections for metadata prompts not covered by an included
        # contrast. They still belong in the run-level matching outputs.
        for prompt_id in all_prompt_ids:
            if prompt_id not in processed_prompts:
                process_prompt_pair([prompt_id])

        if not parts["metrics"]:
            raise ValidationError(
                "every included contrast was skipped; see skipped.json: "
                + "; ".join(item["reason"] for item in skipped)
            )

        if not temp_csv.exists():
            raise ValidationError("No matched detections were produced.")

        temp_csv.replace(final_csv)

    except Exception:
        if temp_csv.exists():
            temp_csv.unlink()
        raise

    match_summary = dict(filter_template or {})
    match_summary.update(filter_totals)
    match_summary["per_prompt_set"] = prompt_filter_stats
    for status, count in status_totals.items():
        match_summary[f"n_{status}"] = count

    results = TransferResults(
        metrics=pd.concat(parts["metrics"], ignore_index=True),
        gaps=pd.concat(parts["gaps"], ignore_index=True),
        detection=pd.concat(parts["detection"], ignore_index=True),
        population=pd.concat(parts["population"], ignore_index=True),
        bootstrap_replicates=pd.concat(
            parts["bootstrap_replicates"], ignore_index=True
        ),
        skipped=skipped,
        calibrator_params=params,
    )

    inputs = {
        "ground_truth": {"path": str(gt_path), "sha256": sha256_file(gt_path)},
        "prompts": {"path": str(pr_path), "sha256": sha256_file(pr_path)},
        "detections": {"path": str(det_path), "sha256": sha256_file(det_path)},
    }
    if cfg.data.contrasts:
        cp = cfg.resolve(cfg.data.contrasts)
        inputs["contrasts"] = {
            "path": str(cp),
            "sha256": sha256_file(cp),
        }

    inference_filtering = {
        k: v for k, v in meta.items() if k != "image_ids"
    }
    _write_json(out / "run_manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_file": cfg.config_path,
        "config": cfg.raw,
        "seed": cfg.seed,
        "inputs": inputs,
        "filtering": {
            "evaluation_time": match_summary,
            "inference_time_meta": inference_filtering,
            "note": (
                "Inference-time thresholds/caps are those recorded by the detector run; "
                "evaluation-time filtering is applied identically to every prompt set."
            ),
        },
        "n_detection_images": int(len(image_ids)),
        "versions": _versions(),
        **manifest_extra,
    })

    split_payload = split.to_dict()
    split_payload["method"] = cfg.split.method
    split_payload["seed"] = cfg.seed
    split_payload["stratification_categories"] = target_categories
    split_payload["category_prevalence"] = split_prevalence

    _write_json(out / "split.json", split_payload)
    _write_json(out / "match_summary.json", match_summary)
    _write_json(out / "calibrator_params.json", results.calibrator_params)
    _write_json(out / "skipped.json", results.skipped)

    results.metrics.to_csv(
        out / "calibration_metrics.csv", index=False, float_format="%.6f"
    )
    results.gaps.to_csv(
        out / "transfer_gaps.csv", index=False, float_format="%.6f"
    )
    results.bootstrap_replicates.to_csv(
        out / "bootstrap_gap_replicates.csv",
        index=False,
        float_format="%.12g",
    )
    results.detection.to_csv(
        out / "detection_metrics.csv", index=False, float_format="%.6f"
    )
    results.population.to_csv(
        out / "calibration_population.csv", index=False
    )
    (out / "summary.md").write_text(
        render_summary(results, meta, cfg, match_summary),
        encoding="utf-8",
    )
    return results


def run(cfg: ExperimentConfig) -> TransferResults:
    det_path = cfg.resolve(cfg.data.detections)
    if det_path.suffix.lower() == ".sqlite" and cfg.experiment.mode == "contrasts":
        return _run_sqlite_contrasts_pipeline(cfg)

    gt_path = cfg.resolve(cfg.data.ground_truth)
    pr_path = cfg.resolve(cfg.data.prompts)
    det_path = cfg.resolve(cfg.data.detections)
    out = cfg.resolve(cfg.output_dir)

    gt = load_ground_truth(gt_path)
    prompt_sets = load_prompt_sets(pr_path, gt.categories)
    dets = load_detections(det_path, gt, prompt_sets)
    check_provenance(dets.meta, gt, prompt_sets, dets.prompt_ids, cfg.experiment.inference_mode)

    contrasts = None
    included_contrasts = []

    if cfg.experiment.mode == "contrasts":
        contrasts = load_contrasts(
            cfg.resolve(cfg.data.contrasts), prompt_sets, gt.categories
        )
        include = set(cfg.experiment.include_relations)
        included_contrasts = [c for c in contrasts if c.relation in include]
        if not included_contrasts:
            raise ConfigError(
                f"no contrast has a relation in experiment.include_relations={sorted(include)}; "
                f"relations present: {sorted({c.relation for c in contrasts})}"
            )

    match = match_detections(
        gt, dets,
        iou_threshold=float(cfg.matching.iou_threshold),
        duplicate_policy=cfg.matching.duplicate_policy,
        min_score=float(cfg.matching.min_score),
        max_dets_per_image_category=cfg.matching.max_dets_per_image_category,
    )

    target_categories = sorted({
        c.target_category_id for c in included_contrasts
    })

    if cfg.split.method == "multilabel_stratified":
        detection_ids = set(int(x) for x in dets.image_ids)
        gt_ids = set(int(x) for x in gt.image_ids)

        extra = sorted(detection_ids - gt_ids)
        if extra:
            raise ValidationError(
                "detections contain image IDs absent from Ground Truth; "
                f"extra={len(extra)}"
            )

        available_ids = sorted(detection_ids)
        available_annotations = gt.annotations.loc[
            gt.annotations["image_id"].isin(available_ids)
        ]

        split = split_images(
            available_ids,
            float(cfg.split.calibration_fraction),
            seed=cfg.seed,
            method="multilabel_stratified",
            annotations=available_annotations,
            stratify_categories=target_categories,
        )
    else:
        split = split_images(
            dets.image_ids,
            float(cfg.split.calibration_fraction),
            seed=cfg.seed,
            method=cfg.split.method,
        )

    split_image_ids = set(split.calibration) | set(split.test)
    split_prevalence = {}
    for category_id in target_categories:
        positive_ids = set(
            gt.annotations.loc[
                (gt.annotations["category_id"] == category_id)
                & (gt.annotations["iscrowd"] == 0)
                & (gt.annotations["image_id"].isin(split_image_ids)),
                "image_id",
            ].astype(int)
        )
        cal_positive = len(positive_ids.intersection(set(split.calibration)))
        test_positive = len(positive_ids.intersection(set(split.test)))
        split_prevalence[str(category_id)] = {
            "category_name": gt.categories[category_id],
            "positive_images_total": len(positive_ids),
            "positive_images_calibration": cal_positive,
            "positive_images_test": test_positive,
            "prevalence_total": len(positive_ids) / len(split_image_ids),
            "prevalence_calibration": cal_positive / len(split.calibration),
            "prevalence_test": test_positive / len(split.test),
        }

    settings = _settings(cfg)
    manifest_extra: Dict = {
        "experiment_mode": cfg.experiment.mode,
        "inference_mode": dets.meta["inference_mode"],
        "split": {
            "method": cfg.split.method,
            "seed": cfg.seed,
            "calibration_fraction": float(cfg.split.calibration_fraction),
            "n_calibration_images": int(len(split.calibration)),
            "n_test_images": int(len(split.test)),
            "stratification_categories": target_categories,
            "category_prevalence": split_prevalence,
        },
    }

    if cfg.experiment.mode == "contrasts":
        results = _run_contrasts(
            cfg, gt, prompt_sets, dets, match, split,
            settings, manifest_extra, contrasts
        )
    else:
        prompts = cfg.evaluation.prompts or dets.prompt_ids
        require_prompts(dets.prompt_ids, prompts, "evaluation.prompts")
        results = run_transfer_experiment(match, split, prompts, sorted(gt.categories), settings,
                                          seed=_derived_seed(cfg.seed, "prompt_sets"))
        results.detection = results.detection.assign(category_scope="all")

    out.mkdir(parents=True, exist_ok=True)
    inputs = {
        "ground_truth": {"path": str(gt_path), "sha256": sha256_file(gt_path)},
        "prompts": {"path": str(pr_path), "sha256": sha256_file(pr_path)},
        "detections": {"path": str(det_path), "sha256": sha256_file(det_path)},
    }
    if cfg.data.contrasts:
        cp = cfg.resolve(cfg.data.contrasts)
        inputs["contrasts"] = {"path": str(cp), "sha256": sha256_file(cp)}
    inference_filtering = {k: v for k, v in dets.meta.items() if k not in ("image_ids",)}
    _write_json(out / "run_manifest.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_file": cfg.config_path,
        "config": cfg.raw,
        "seed": cfg.seed,
        "inputs": inputs,
        "filtering": {
            "evaluation_time": match.filter_summary,
            "inference_time_meta": inference_filtering,
            "note": "Inference-time thresholds/caps are those recorded by the detector run; "
                    "evaluation-time filtering is applied identically to every prompt set.",
        },
        "n_detection_images": int(len(dets.image_ids)),
        "versions": _versions(),
        **manifest_extra,
    })
    split_payload = split.to_dict()
    split_payload["method"] = cfg.split.method
    split_payload["seed"] = cfg.seed
    split_payload["stratification_categories"] = target_categories
    split_payload["category_prevalence"] = split_prevalence
    _write_json(out / "split.json", split_payload)
    _write_json(out / "match_summary.json", match.filter_summary)
    _write_json(out / "calibrator_params.json", results.calibrator_params)
    _write_json(out / "skipped.json", results.skipped)
    match.detections.to_csv(out / "matched_detections.csv", index=False)
    results.metrics.to_csv(out / "calibration_metrics.csv", index=False, float_format="%.6f")
    results.gaps.to_csv(out / "transfer_gaps.csv", index=False, float_format="%.6f")
    results.detection.to_csv(out / "detection_metrics.csv", index=False, float_format="%.6f")
    results.population.to_csv(out / "calibration_population.csv", index=False)
    (out / "summary.md").write_text(render_summary(results, dets.meta, cfg, match.filter_summary), encoding="utf-8")
    return results


# --------------------------------------------------------------------------- #
# Human-readable summary
# --------------------------------------------------------------------------- #
def _fmt(row) -> str:
    if not np.isfinite(row["point"]):
        return "n/a"
    if np.isfinite(row["ci_low"]):
        return f"{row['point']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
    return f"{row['point']:.4f}"


def _units(df: pd.DataFrame):
    if "contrast_id" in df.columns:
        for cid, g in df.groupby("contrast_id", sort=False):
            yield f"Contrast `{cid}` (target category {g.target_category_id.iloc[0]}, relation {g.relation.iloc[0]})", g
    else:
        yield "All prompt sets (exploratory, not isolated)", df


def render_summary(res: TransferResults, meta: Dict, cfg: ExperimentConfig, match_summary=None) -> str:
    lines = []
    indep = meta.get("inference_mode") == "independent_class_queries"
    if meta.get("synthetic"):
        lines += ["> **SYNTHETIC DATA.** These numbers come from a generated toy dataset with",
                  "> planted effects. They say nothing about real detectors and must not be",
                  "> reported as experimental evidence. They exist only to exercise the pipeline.", ""]
    lines += [f"Inference mode: **{meta.get('inference_mode')}**", ""]
    if indep:
        lines += ["> **Class-conditional proposal scoring (independent_class_queries).** Every OWLv2",
                  "> image query is scored independently for every class (sigmoid of its class logit) and",
                  "> may appear as a candidate for several classes; no NMS and no max over classes. These",
                  "> are NOT standard OWLv2 post-processed detections, and the AP/recall below are",
                  "> class-conditional proposal metrics, not COCO detection AP. Many overlapping proposals",
                  "> per object are expected; under duplicate policy 'negative' they are labelled 0.", ""]
    if match_summary:
        lines += ["Candidate composition after matching (all prompt sets, all categories): "
                  f"{match_summary.get('n_tp')} tp, {match_summary.get('n_fp')} fp, "
                  f"{match_summary.get('n_duplicate')} duplicate, "
                  f"{match_summary.get('n_ignored_crowd')} ignored (crowd).", ""]
    lvl = int(round(cfg.bootstrap.confidence_level * 100))
    cap = cfg.matching.max_dets_per_image_category
    lines += [
        "# Calibration transfer summary", "",
        f"Mode: **{cfg.experiment.mode}**"
        + (f" (relations included: {', '.join(cfg.experiment.include_relations)})" if cfg.experiment.mode == "contrasts" else ""),
        f"Bootstrap: {cfg.bootstrap.n_replicates} image-cluster replicates, {lvl}% percentile CIs, "
        f"calibration-set refitting = {cfg.bootstrap.resample_calibration}.",
        f"Matching IoU {cfg.matching.iou_threshold}, duplicate policy '{cfg.matching.duplicate_policy}', "
        f"evaluation cap: {'none' if cap is None else f'{cap} per image per category'}.",
        "Platt scaling (a > 0) is the primary calibration method; isotonic regression is secondary.",
        "Metrics are detection-level (scored detections only). Adaptive ECE uses "
        f"{cfg.evaluation.n_bins} equal-mass bins; it is **not** LaECE.", "",
    ]
    for title, m_all in _units(res.metrics):
        lines += [f"## {title}", ""]
        g_all = res.gaps
        if "contrast_id" in g_all.columns:
            g_all = g_all[g_all.contrast_id == m_all.contrast_id.iloc[0]]
        for metric in ("adaptive_ece", "brier"):
            lines += [f"### {metric} on test images (lower is better)", "",
                      "| target | condition | method (role) | source | value [CI] |", "|---|---|---|---|---|"]
            for _, r in m_all[m_all.metric == metric].iterrows():
                lines.append(f"| {r.target_prompt} | {r.condition} | {r.method} ({r.analysis_role}) | "
                             f"{r.source_prompt} | {_fmt(r)} |")
            lines += ["", f"Transfer gap vs same-prompt oracle ({metric}):", "",
                      "| target | condition | method | source | gap [CI] |", "|---|---|---|---|---|"]
            g = g_all[(g_all.metric == metric) & (g_all.reference == "oracle")]
            for _, r in g.iterrows():
                lines.append(f"| {r.target_prompt} | {r.condition} | {r.method} | {r.source_prompt} | {_fmt(r)} |")
            lines.append("")
    lines += ["## Detection quality on test images (separate from calibration)", "",
              "Recall counts missed objects, which calibration metrics cannot see. In contrast mode,",
              "`non_target_spillover_check` rows show whether changing one query altered other categories.", "",
              "| unit | scope | target | condition | method | source | mAP@IoU" + (" (proposal-level)" if indep else "") + " | recall | missed GT | detections |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in res.detection.iterrows():
        unit = r.get("contrast_id", "-")
        lines.append(f"| {unit} | {r.category_scope} | {r.target_prompt} | {r.condition} | {r.method} | "
                     f"{r.source_prompt} | {r['map']:.4f} | {r.recall:.4f} | {r.n_missed_gt} | {r.n_detections} |")
    lines.append("")
    if res.skipped:
        lines += ["## Skipped (insufficient data)", ""]
        lines += [f"- {s.get('contrast_id', '')} {s['method']} from {s['source']}: {s['reason']}" for s in res.skipped]
        lines.append("")
    return "\n".join(lines)
