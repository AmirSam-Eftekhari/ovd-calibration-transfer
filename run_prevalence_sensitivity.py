from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ovd_calib.calibrators import PlattCalibrator
from ovd_calib.bootstrap import ClusterIndex, resample_positions
from ovd_calib.metrics import METRICS, all_metrics
from ovd_calib.prevalence import adjust_platt_intercept


ROOT = Path("results/coco_full_5000_sqlite")
CSV_PATH = ROOT / "matched_detections.csv"
SPLIT_PATH = ROOT / "split.json"
CONTRASTS_PATH = Path("data/coco/contrasts.json")
OUT = Path("results/prevalence_sensitivity")

N_BOOTSTRAP = 10000
N_BINS = 15
SEED = 20261212
MIN_POSITIVES = 20
MIN_NEGATIVES = 20
MIN_SLOPE = 1e-3
TARGET_SMOOTHING = True

CATEGORY_NAMES = {
    3: "car", 4: "motorcycle", 9: "boat",
    10: "traffic_light", 46: "wine_glass",
    47: "cup", 48: "fork", 50: "spoon",
    51: "bowl", 63: "couch", 67: "dining_table",
    72: "tv", 76: "keyboard", 77: "cell_phone",
    84: "book",
}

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
            f"Insufficient calibration data: {context}; "
            f"positive={positives}, negative={negatives}"
        )

    model = make_platt()
    model.fit(scores, labels, context=context)

    if not model.converged:
        raise RuntimeError(f"Platt optimizer did not converge: {context}")

    return model, labels


def evaluate(model, scores, labels, idx):
    return all_metrics(model.predict(scores[idx]), labels[idx], N_BINS)


def prevalence(labels):
    if len(labels) == 0:
        raise RuntimeError("Empty labels in prevalence calculation.")
    return float(np.mean(labels))


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(CSV_PATH)

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    cal_ids = np.sort(np.asarray(split["calibration"], dtype=np.int64))
    test_ids = np.sort(np.asarray(split["test"], dtype=np.int64))

    if np.intersect1d(cal_ids, test_ids).size:
        raise RuntimeError("Calibration/test image overlap.")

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
        raise RuntimeError("Contrast targets do not match CROSS_SOURCES.")

    for cid in target_ids:
        if contrasts[cid]["canonical_prompt_set"] != "base":
            raise RuntimeError(f"Unexpected canonical prompt for {cid}.")

    prompt_ids = {"base"}
    for cid in target_ids:
        prompt_ids.add(contrasts[cid]["alternate_prompt_set"])

    category_ids = sorted({
        cid
        for target, sources in CROSS_SOURCES.items()
        for cid in [target, *sources]
    })

    parts = {
        ("base", cid, part): []
        for cid in category_ids
        for part in ("calibration", "test")
    }

    for cid in target_ids:
        alt = contrasts[cid]["alternate_prompt_set"]
        parts[(alt, cid, "calibration")] = []

    usecols = [
        "image_id", "prompt_id", "category_id",
        "score", "in_calibration", "label",
    ]

    print("Prevalence-adjustment sensitivity experiment")
    print("Targets:", [CATEGORY_NAMES[c] for c in target_ids])
    print("Bootstrap replicates:", N_BOOTSTRAP)
    print("Reading matched detections...")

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
            raise RuntimeError("Rows outside split.json detected.")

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
            raise RuntimeError(f"No eligible detections for {key}.")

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
            "scores": scores,
            "labels": labels,
            "index": index,
        }

        positives = int(labels.sum())
        negatives = len(labels) - positives

        if part == "calibration":
            if positives < MIN_POSITIVES or negatives < MIN_NEGATIVES:
                raise RuntimeError(f"Insufficient calibration data: {key}")

        print(
            f"{prompt:30s} {CATEGORY_NAMES[cid]:16s} "
            f"{part:12s} n={len(labels):7d} "
            f"pos={positives:5d} neg={negatives:7d}"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    point_rows = []
    gap_rows = []
    replicate_rows = []
    metadata = {}

    for target_number, target_id in enumerate(target_ids, start=1):
        target_name = CATEGORY_NAMES[target_id]
        alt_prompt = contrasts[target_id]["alternate_prompt_set"]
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

        target_cal = data[("base", target_id, "calibration")]
        target_test = data[("base", target_id, "test")]

        test_scores = target_test["scores"]
        test_labels = target_test["labels"]
        full_test_idx = np.arange(len(test_scores), dtype=np.int64)
        full_cal_pos = np.arange(len(cal_ids), dtype=np.int64)

        # Full-split point estimates.
        full_models = {}
        full_cal_labels = {}

        for name, source in sources.items():
            full_models[name], full_cal_labels[name] = fit_model(
                source, full_cal_pos, f"{target_name}/{name}/full"
            )

        full_target_labels = target_cal["labels"]

        full_adjusted = {
            name: adjust_platt_intercept(
                full_models[name],
                full_cal_labels[name],
                full_target_labels,
            )
            for name in ("cross1", "cross2")
        }

        point = {
            "lexical": evaluate(
                full_models["lexical"], test_scores, test_labels, full_test_idx
            ),
            "cross1": evaluate(
                full_models["cross1"], test_scores, test_labels, full_test_idx
            ),
            "cross2": evaluate(
                full_models["cross2"], test_scores, test_labels, full_test_idx
            ),
            "cross1_adjusted": evaluate(
                full_adjusted["cross1"], test_scores, test_labels, full_test_idx
            ),
            "cross2_adjusted": evaluate(
                full_adjusted["cross2"], test_scores, test_labels, full_test_idx
            ),
            "oracle": evaluate(
                full_models["oracle"], test_scores, test_labels, full_test_idx
            ),
            "uncalibrated": all_metrics(
                test_scores, test_labels, N_BINS
            ),
        }

        for condition, values in point.items():
            for metric, value in values.items():
                point_rows.append({
                    "target": target_name,
                    "target_category_id": target_id,
                    "condition": condition,
                    "metric": metric,
                    "value": float(value),
                })

        conditions = list(point)
        boot = {
            condition: np.full(
                (N_BOOTSTRAP, len(METRICS)), np.nan, dtype=np.float64
            )
            for condition in conditions
        }

        prevalence_rows = []

        for b in range(N_BOOTSTRAP):
            cal_pos = resample_positions(rng, len(cal_ids))
            test_pos = resample_positions(rng, len(test_ids))

            try:
                fitted = {}
                sampled_labels = {}

                for name, source in sources.items():
                    fitted[name], sampled_labels[name] = fit_model(
                        source,
                        cal_pos,
                        f"{target_name}/{name}/bootstrap_{b}",
                    )

                # Target prevalence is estimated from the same
                # resampled target calibration images in this replicate.
                target_cal_idx = target_cal["index"].gather(cal_pos)
                target_cal_labels_b = target_cal["labels"][target_cal_idx]
                pi_target = prevalence(target_cal_labels_b)

                adjusted = {}
                for name in ("cross1", "cross2"):
                    pi_source = prevalence(sampled_labels[name])
                    adjusted[name] = adjust_platt_intercept(
                        fitted[name],
                        sampled_labels[name],
                        target_cal_labels_b,
                    )
                    prevalence_rows.append({
                        "target": target_name,
                        "replicate": b,
                        "source": name,
                        "pi_source": pi_source,
                        "pi_target": pi_target,
                    })

                test_idx = target_test["index"].gather(test_pos)
                if len(test_idx) == 0:
                    raise RuntimeError("Empty bootstrap test detections.")

                values = {
                    "lexical": evaluate(
                        fitted["lexical"], test_scores, test_labels, test_idx
                    ),
                    "cross1": evaluate(
                        fitted["cross1"], test_scores, test_labels, test_idx
                    ),
                    "cross2": evaluate(
                        fitted["cross2"], test_scores, test_labels, test_idx
                    ),
                    "cross1_adjusted": evaluate(
                        adjusted["cross1"], test_scores, test_labels, test_idx
                    ),
                    "cross2_adjusted": evaluate(
                        adjusted["cross2"], test_scores, test_labels, test_idx
                    ),
                    "oracle": evaluate(
                        fitted["oracle"], test_scores, test_labels, test_idx
                    ),
                    "uncalibrated": all_metrics(
                        test_scores[test_idx],
                        test_labels[test_idx],
                        N_BINS,
                    ),
                }

                for condition, metrics in values.items():
                    boot[condition][b] = [
                        metrics[m] for m in METRICS
                    ]

            except Exception as exc:
                raise RuntimeError(
                    f"Bootstrap failed: {target_name}, replicate={b}"
                ) from exc

            if (b + 1) % 500 == 0:
                print(f"  Bootstrap: {b + 1}/{N_BOOTSTRAP}")

        for condition, values in boot.items():
            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"Non-finite bootstrap results: {target_name}/{condition}"
                )

        for b in range(N_BOOTSTRAP):
            row = {
                "target": target_name,
                "target_category_id": target_id,
                "replicate": b,
            }
            for condition, values in boot.items():
                for j, metric in enumerate(METRICS):
                    row[f"{condition}_{metric}"] = float(values[b, j])
            replicate_rows.append(row)

        comparisons = [
            ("cross1_adjusted", "lexical"),
            ("cross2_adjusted", "lexical"),
            ("cross1", "cross1_adjusted"),
            ("cross2", "cross2_adjusted"),
            ("cross1_adjusted", "uncalibrated"),
            ("cross2_adjusted", "uncalibrated"),
            ("lexical", "uncalibrated"),
            ("cross1_adjusted", "oracle"),
            ("cross2_adjusted", "oracle"),
        ]

        for condition_a, condition_b in comparisons:
            for j, metric in enumerate(METRICS):
                point_diff = (
                    point[condition_a][metric] - point[condition_b][metric]
                )
                replicate_diff = (
                    boot[condition_a][:, j] - boot[condition_b][:, j]
                )

                if not np.isfinite(replicate_diff).all():
                    raise RuntimeError("Non-finite paired bootstrap differences.")

                gap_rows.append({
                    "target": target_name,
                    "target_category_id": target_id,
                    "comparison": f"{condition_a}_minus_{condition_b}",
                    "metric": metric,
                    "point": float(point_diff),
                    "ci_95_low": float(np.quantile(replicate_diff, 0.025)),
                    "ci_95_high": float(np.quantile(replicate_diff, 0.975)),
                    "ci_99_5_low": float(np.quantile(replicate_diff, 0.0025)),
                    "ci_99_5_high": float(np.quantile(replicate_diff, 0.9975)),
                    "bootstrap_sd": float(np.std(replicate_diff, ddof=1)),
                    "n_valid": int(len(replicate_diff)),
                })

        metadata[target_name] = {
            "target_category_id": target_id,
            "alternate_prompt": alt_prompt,
            "cross1_source": CATEGORY_NAMES[source1_id],
            "cross2_source": CATEGORY_NAMES[source2_id],
            "calibration_images": len(cal_ids),
            "test_images": len(test_ids),
            "target_calibration_detection_prevalence": prevalence(
                target_cal["labels"]
            ),
            "interpretation": (
                "Target-prevalence-informed label-shift sensitivity analysis; "
                "uses target calibration labels and is not label-free transfer."
            ),
        }

        pd.DataFrame(prevalence_rows).to_csv(
            OUT / f"{target_name}_bootstrap_prevalence.csv", index=False
        )

        print(f"  Completed {target_name}.")

    pd.DataFrame(point_rows).to_csv(OUT / "point_metrics.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(OUT / "paired_gaps.csv", index=False)
    pd.DataFrame(replicate_rows).to_csv(
        OUT / "bootstrap_replicates.csv", index=False
    )

    (OUT / "metadata.json").write_text(
        json.dumps({
            "experiment": "target-prevalence-informed intercept adjustment",
            "n_bootstrap": N_BOOTSTRAP,
            "seed": SEED,
            "n_bins": N_BINS,
            "adjustment": "b_adj = b_source + logit(pi_target) - logit(pi_source)",
            "prevalence_unit": "eligible detection-level calibration rows",
            "target_prevalence_uses_target_calibration_labels": True,
            "label_shift_assumption": (
                "The adjustment is diagnostic and assumes class-conditional "
                "score distributions are invariant between source and target."
            ),
            "targets": metadata,
        }, indent=2),
        encoding="utf-8",
    )

    print("\nSUCCESS")
    print("Output:", OUT.resolve())
    print("Point metrics:", len(point_rows))
    print("Paired gaps:", len(gap_rows))
    print("Bootstrap target replicates:", len(replicate_rows))


if __name__ == "__main__":
    main()
