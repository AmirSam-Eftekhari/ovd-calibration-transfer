from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ovd_calib.calibrators import PlattCalibrator
from ovd_calib.bootstrap import ClusterIndex, resample_positions, percentile_ci
from ovd_calib.metrics import METRICS, all_metrics


ROOT = Path("results/coco_full_5000_sqlite")
CSV_PATH = ROOT / "matched_detections.csv"
SPLIT_PATH = ROOT / "split.json"
CONTRASTS_PATH = Path("data/coco/contrasts.json")
OUT = Path("results/matched_transfer_comparison")

N_BOOTSTRAP = 10000
N_BINS = 15
SEED = 20261211
CONFIDENCE_LEVEL = 0.95

MIN_POSITIVES = 20
MIN_NEGATIVES = 20
MIN_SLOPE = 1e-3
TARGET_SMOOTHING = True

CATEGORY_NAMES = {
    3: "car",
    4: "motorcycle",
    9: "boat",
    10: "traffic_light",
    46: "wine_glass",
    47: "cup",
    48: "fork",
    50: "spoon",
    51: "bowl",
    63: "couch",
    67: "dining_table",
    72: "tv",
    76: "keyboard",
    77: "cell_phone",
    84: "book",
}

# Selected cross-category source classes.
# The two sources are evaluated separately, never pooled.
CROSS_SOURCES = {
    3: [84, 67],
    4: [9, 46],
    63: [47, 51],
    72: [76, 10],
    77: [50, 48],
}


def make_platt():
    return PlattCalibrator(
        min_positives=MIN_POSITIVES,
        min_negatives=MIN_NEGATIVES,
        target_smoothing=TARGET_SMOOTHING,
        min_slope=MIN_SLOPE,
    )


def fit_model(source, positions, context):
    idx = source["index"].gather(positions)

    scores = source["scores"][idx]
    labels = source["labels"][idx]

    positives = int(labels.sum())
    negatives = len(labels) - positives

    if positives < MIN_POSITIVES or negatives < MIN_NEGATIVES:
        raise RuntimeError(
            f"Insufficient bootstrap calibration data: {context}; "
            f"positive={positives}, negative={negatives}"
        )

    model = make_platt()
    model.fit(scores, labels, context=context)
    return model


def fit_full_model(source, context):
    return fit_model(
        source,
        np.arange(source["index"].n_clusters, dtype=np.int64),
        context,
    )


def evaluate_model(model, target_scores, target_labels, target_idx):
    predictions = model.predict(target_scores[target_idx])
    return all_metrics(predictions, target_labels[target_idx], N_BINS)


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    cal_ids = np.sort(np.asarray(split["calibration"], dtype=np.int64))
    test_ids = np.sort(np.asarray(split["test"], dtype=np.int64))

    if np.intersect1d(cal_ids, test_ids).size:
        raise RuntimeError("Calibration and test image sets overlap.")

    if len(np.unique(cal_ids)) != len(cal_ids):
        raise RuntimeError("Duplicate calibration image IDs.")

    if len(np.unique(test_ids)) != len(test_ids):
        raise RuntimeError("Duplicate test image IDs.")

    cal_set = set(cal_ids.tolist())
    test_set = set(test_ids.tolist())

    contrast_data = json.loads(
        CONTRASTS_PATH.read_text(encoding="utf-8")
    )["contrasts"]

    contrasts = {
        int(item["target_category_id"]): item
        for item in contrast_data
    }

    target_ids = sorted(CROSS_SOURCES)

    if set(target_ids) != set(contrasts):
        raise RuntimeError(
            "The contrast file and configured target categories differ."
        )

    for cid in target_ids:
        item = contrasts[cid]
        if item["canonical_prompt_set"] != "base":
            raise RuntimeError(f"Unexpected canonical prompt for {cid}.")

    prompt_ids = {"base"}
    for cid in target_ids:
        prompt_ids.add(contrasts[cid]["alternate_prompt_set"])

    category_ids = sorted({
        cid
        for target, sources in CROSS_SOURCES.items()
        for cid in [target, *sources]
    })

    # Base prompt: all target and control categories, both splits.
    # Alternate prompts: only their corresponding target category,
    # calibration split only.
    parts = {
        ("base", cid, part): []
        for cid in category_ids
        for part in ("calibration", "test")
    }

    for cid in target_ids:
        alt = contrasts[cid]["alternate_prompt_set"]
        parts[(alt, cid, "calibration")] = []

    usecols = [
        "image_id",
        "prompt_id",
        "category_id",
        "score",
        "in_calibration",
        "label",
    ]

    print("Experiment: matched lexical vs cross-category transfer")
    print("Targets:", [CATEGORY_NAMES[c] for c in target_ids])
    print("Prompt IDs:", sorted(prompt_ids))
    print("Categories:", category_ids)
    print("Calibration images:", len(cal_ids))
    print("Test images:", len(test_ids))
    print("Bootstrap replicates:", N_BOOTSTRAP)
    print("\nReading selected rows from matched_detections.csv...")

    selected_prompts = set(prompt_ids)
    selected_categories = set(category_ids)

    for chunk_no, chunk in enumerate(
        pd.read_csv(CSV_PATH, usecols=usecols, chunksize=500_000),
        start=1,
    ):
        mask = (
            chunk["prompt_id"].isin(selected_prompts)
            & chunk["category_id"].isin(selected_categories)
            & chunk["in_calibration"].eq(True)
            & chunk["label"].notna()
        )
        chunk = chunk.loc[mask]

        if chunk.empty:
            continue

        cal_mask = chunk["image_id"].isin(cal_set)
        test_mask = chunk["image_id"].isin(test_set)

        if not (cal_mask | test_mask).all():
            raise RuntimeError(
                "Selected detections contain image IDs outside split.json."
            )

        for prompt in selected_prompts:
            prompt_rows = chunk[chunk["prompt_id"] == prompt]
            if prompt_rows.empty:
                continue

            for cid in selected_categories:
                sub = prompt_rows[prompt_rows["category_id"] == cid]
                if sub.empty:
                    continue

                for part, mask_part in (
                    ("calibration", sub["image_id"].isin(cal_set)),
                    ("test", sub["image_id"].isin(test_set)),
                ):
                    key = (prompt, cid, part)

                    # Ignore prompt/category/split combinations that
                    # are not required by this experiment.
                    if key not in parts:
                        continue

                    selected = sub.loc[
                        mask_part, ["image_id", "score", "label"]
                    ]
                    if not selected.empty:
                        parts[key].append(
                            selected.to_numpy(dtype=np.float64)
                        )

        if chunk_no % 10 == 0:
            print(f"  Processed {chunk_no} chunks...")

    data = {}

    print("\nBuilding image-cluster indices...")

    for key, blocks in parts.items():
        prompt, cid, part = key
        image_ids = cal_ids if part == "calibration" else test_ids

        if not blocks:
            raise RuntimeError(
                f"No eligible detections for {prompt}/{cid}/{part}."
            )

        arr = np.concatenate(blocks, axis=0)

        images = arr[:, 0].astype(np.int64)
        scores = arr[:, 1].astype(np.float64)
        labels = arr[:, 2].astype(np.float64)

        if not np.all(np.isfinite(scores)):
            raise RuntimeError(f"Non-finite scores in {key}.")

        if scores.min() < 0 or scores.max() > 1:
            raise RuntimeError(f"Scores outside [0,1] in {key}.")

        if not np.all(np.isin(labels, [0.0, 1.0])):
            raise RuntimeError(f"Non-binary labels in {key}.")

        index = ClusterIndex.build(images, image_ids)

        data[key] = {
            "images": images,
            "scores": scores,
            "labels": labels,
            "index": index,
        }

        positives = int(labels.sum())
        negatives = len(labels) - positives

        if part == "calibration":
            if positives < MIN_POSITIVES or negatives < MIN_NEGATIVES:
                raise RuntimeError(
                    f"Insufficient full calibration data for {key}: "
                    f"{positives} positives, {negatives} negatives."
                )

        print(
            f"{prompt:32s} {CATEGORY_NAMES[cid]:16s} {part:12s} "
            f"n={len(labels):7d} pos={positives:5d} neg={negatives:7d}"
        )

    # Verify that all prompt/category datasets use the same image slots.
    for cid in target_ids:
        alt = contrasts[cid]["alternate_prompt_set"]

        for prompt in ("base", alt):
            source = data[(prompt, cid, "calibration")]
            if source["index"].n_clusters != len(cal_ids):
                raise RuntimeError("Calibration cluster count mismatch.")

        target_test = data[("base", cid, "test")]
        if target_test["index"].n_clusters != len(test_ids):
            raise RuntimeError("Test cluster count mismatch.")

    OUT.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    point_rows = []
    gap_rows = []
    replicate_rows = []
    parameter_rows = []
    target_metadata = {}

    comparisons = [
        ("cross1", "lexical"),
        ("cross2", "lexical"),
        ("cross1", "oracle"),
        ("cross2", "oracle"),
        ("lexical", "oracle"),
        ("cross1", "uncalibrated"),
        ("cross2", "uncalibrated"),
        ("lexical", "uncalibrated"),
        ("cross1", "cross2"),
    ]

    for target_number, target_id in enumerate(target_ids, start=1):
        contrast = contrasts[target_id]
        target_name = CATEGORY_NAMES[target_id]
        alt_prompt = contrast["alternate_prompt_set"]
        source1_id, source2_id = CROSS_SOURCES[target_id]

        print(
            f"\n[{target_number}/{len(target_ids)}] "
            f"Target: {target_name}"
        )

        sources = {
            "lexical": data[(alt_prompt, target_id, "calibration")],
            "cross1": data[("base", source1_id, "calibration")],
            "cross2": data[("base", source2_id, "calibration")],
            "oracle": data[("base", target_id, "calibration")],
        }

        target_test = data[("base", target_id, "test")]
        target_test_scores = target_test["scores"]
        target_test_labels = target_test["labels"]

        # Full-split point estimates.
        full_positions = np.arange(len(cal_ids), dtype=np.int64)

        models = {
            name: fit_full_model(
                source,
                context=f"{target_name}/{name}/full",
            )
            for name, source in sources.items()
        }

        full_test_idx = np.arange(
            len(target_test_scores), dtype=np.int64
        )

        point = {
            name: evaluate_model(
                model,
                target_test_scores,
                target_test_labels,
                full_test_idx,
            )
            for name, model in models.items()
        }

        point["uncalibrated"] = all_metrics(
            target_test_scores,
            target_test_labels,
            N_BINS,
        )

        for condition, values in point.items():
            for metric, value in values.items():
                point_rows.append({
                    "target": target_name,
                    "target_category_id": target_id,
                    "condition": condition,
                    "metric": metric,
                    "value": value,
                })

        parameter_rows.append({
            "target": target_name,
            "target_category_id": target_id,
            "alternate_prompt": alt_prompt,
            "cross1_source": CATEGORY_NAMES[source1_id],
            "cross1_source_id": source1_id,
            "cross2_source": CATEGORY_NAMES[source2_id],
            "cross2_source_id": source2_id,
            "models": {
                name: model.params()
                for name, model in models.items()
            },
        })

        # One shared calibration and test image resample per replicate.
        # Every condition uses these exact same position vectors.
        boot = {
            condition: np.full(
                (N_BOOTSTRAP, len(METRICS)),
                np.nan,
                dtype=np.float64,
            )
            for condition in (
                "lexical",
                "cross1",
                "cross2",
                "oracle",
                "uncalibrated",
            )
        }

        for b in range(N_BOOTSTRAP):
            cal_pos = resample_positions(rng, len(cal_ids))
            test_pos = resample_positions(rng, len(test_ids))

            try:
                replicate_models = {
                    name: fit_model(
                        source,
                        cal_pos,
                        context=f"{target_name}/{name}/bootstrap_{b}",
                    )
                    for name, source in sources.items()
                }

                test_idx = target_test["index"].gather(test_pos)

                if len(test_idx) == 0:
                    raise RuntimeError("Bootstrap test sample has no detections.")

                y_b = target_test_labels[test_idx]

                values = {
                    name: evaluate_model(
                        model,
                        target_test_scores,
                        target_test_labels,
                        test_idx,
                    )
                    for name, model in replicate_models.items()
                }

                values["uncalibrated"] = all_metrics(
                    target_test_scores[test_idx],
                    y_b,
                    N_BINS,
                )

                for condition, metrics in values.items():
                    boot[condition][b] = [
                        metrics[m] for m in METRICS
                    ]

            except Exception as exc:
                raise RuntimeError(
                    f"Bootstrap failed: target={target_name}, "
                    f"replicate={b}, seed={SEED}"
                ) from exc

            if (b + 1) % 250 == 0:
                print(
                    f"  Bootstrap: {b + 1}/{N_BOOTSTRAP}"
                )

        # Strict completeness check: no silently failed replicates.
        for condition, values in boot.items():
            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"Non-finite bootstrap values: {target_name}/{condition}"
                )

        # Preserve all condition-level replicate metrics.
        for b in range(N_BOOTSTRAP):
            row = {
                "target": target_name,
                "target_category_id": target_id,
                "replicate": b,
            }

            for condition, values in boot.items():
                for j, metric in enumerate(METRICS):
                    row[f"{condition}_{metric}"] = float(
                        values[b, j]
                    )

            replicate_rows.append(row)

        # Paired differences: condition A minus condition B.
        for condition_a, condition_b in comparisons:
            for j, metric in enumerate(METRICS):
                point_diff = (
                    point[condition_a][metric]
                    - point[condition_b][metric]
                )

                replicate_diff = (
                    boot[condition_a][:, j]
                    - boot[condition_b][:, j]
                )

                ci = percentile_ci(
                    replicate_diff,
                    point_diff,
                    CONFIDENCE_LEVEL,
                )

                if ci["n_valid"] != N_BOOTSTRAP:
                    raise RuntimeError(
                        f"Incomplete CI replicates: {target_name}, "
                        f"{condition_a}-{condition_b}, {metric}"
                    )

                gap_rows.append({
                    "target": target_name,
                    "target_category_id": target_id,
                    "comparison": f"{condition_a}_minus_{condition_b}",
                    "metric": metric,
                    **ci,
                })

        target_metadata[target_name] = {
            "target_category_id": target_id,
            "canonical_prompt": "base",
            "alternate_prompt": alt_prompt,
            "cross1_source": CATEGORY_NAMES[source1_id],
            "cross1_source_id": source1_id,
            "cross2_source": CATEGORY_NAMES[source2_id],
            "cross2_source_id": source2_id,
            "calibration_images": len(cal_ids),
            "test_images": len(test_ids),
            "calibration_detections": {
                name: int(len(source["labels"]))
                for name, source in sources.items()
            },
            "test_detections": int(len(target_test_labels)),
            "bootstrap_replicates": N_BOOTSTRAP,
            "bootstrap_failures": 0,
        }

        print(
            "  Adaptive ECE:",
            "lexical =", round(point["lexical"]["adaptive_ece"], 6),
            "| cross1 =", round(point["cross1"]["adaptive_ece"], 6),
            "| cross2 =", round(point["cross2"]["adaptive_ece"], 6),
            "| oracle =", round(point["oracle"]["adaptive_ece"], 6),
            "| raw =", round(point["uncalibrated"]["adaptive_ece"], 6),
        )

    # Write outputs only after all targets complete successfully.
    pd.DataFrame(point_rows).to_csv(
        OUT / "point_metrics.csv",
        index=False,
    )

    pd.DataFrame(gap_rows).to_csv(
        OUT / "paired_gaps.csv",
        index=False,
    )

    pd.DataFrame(replicate_rows).to_csv(
        OUT / "bootstrap_replicates.csv",
        index=False,
    )

    (OUT / "calibrator_params.json").write_text(
        json.dumps(parameter_rows, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "experiment": "matched lexical versus cross-category transfer",
        "model": "google/owlv2-base-patch16-ensemble",
        "dataset": "COCO val2017",
        "inference_mode": "independent_class_queries",
        "evaluation_population": (
            "Eligible scored detections for each target category; "
            "base-prompt target test detections are shared by all conditions."
        ),
        "seed": SEED,
        "n_bootstrap": N_BOOTSTRAP,
        "confidence_level": CONFIDENCE_LEVEL,
        "bootstrap_unit": "image",
        "paired_resampling": True,
        "shared_calibration_resamples": True,
        "shared_test_resamples": True,
        "calibration_images": len(cal_ids),
        "test_images": len(test_ids),
        "n_bins": N_BINS,
        "metrics": list(METRICS),
        "calibrator": "Platt",
        "min_positives": MIN_POSITIVES,
        "min_negatives": MIN_NEGATIVES,
        "target_smoothing": TARGET_SMOOTHING,
        "min_slope": MIN_SLOPE,
        "conditions": [
            "lexical",
            "cross1",
            "cross2",
            "oracle",
            "uncalibrated",
        ],
        "comparisons": [
            f"{a}_minus_{b}" for a, b in comparisons
        ],
        "source_selection": (
            "Selected cross-category source classes carried over from the "
            "existing negative-control experiment; each source is evaluated "
            "separately and no source is selected based on these results."
        ),
        "targets": target_metadata,
        "interpretation_warning": (
            "Confidence intervals crossing zero do not establish "
            "equivalence. Brier and NLL combine calibration and "
            "resolution; ECE is binning-dependent. These are detection-level "
            "metrics, not standard COCO AP or localization-aware ECE."
        ),
    }

    (OUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n========== EXPERIMENT COMPLETE ==========")
    print("Output:", OUT.resolve())
    print("Point rows:", len(point_rows))
    print("Paired gap rows:", len(gap_rows))
    print("Bootstrap replicate rows:", len(replicate_rows))
    print("Expected replicate rows:", len(target_ids) * N_BOOTSTRAP)
    print("Bootstrap failures: 0")


if __name__ == "__main__":
    main()
