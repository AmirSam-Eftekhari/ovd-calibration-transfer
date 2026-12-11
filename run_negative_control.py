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
OUT = Path("results/negative_control_cross_category")

N_BOOTSTRAP = 1000
N_BINS = 15
SEED = 20261210

PAIRS = {
    "car": [(3, 84), (3, 67)],
    "motorcycle": [(4, 9), (4, 46)],
    "couch": [(63, 47), (63, 51)],
    "tv": [(72, 76), (72, 10)],
    "cell_phone": [(77, 50), (77, 48)],
}

CATEGORY_NAMES = {
    3: "car", 84: "book", 67: "dining_table",
    4: "motorcycle", 9: "boat", 46: "wine_glass",
    63: "couch", 47: "cup", 51: "bowl",
    72: "tv", 76: "keyboard", 10: "traffic_light",
    77: "cell_phone", 50: "spoon", 48: "fork",
}

MIN_POSITIVES = 20
MIN_NEGATIVES = 20
MIN_SLOPE = 1e-3
TARGET_SMOOTHING = True

OUT.mkdir(parents=True, exist_ok=True)

split = json.loads((ROOT / "split.json").read_text(encoding="utf-8"))
cal_ids = np.sort(np.asarray(split["calibration"], dtype=np.int64))
test_ids = np.sort(np.asarray(split["test"], dtype=np.int64))

cal_set = set(cal_ids.tolist())
test_set = set(test_ids.tolist())

all_categories = sorted({
    cid
    for target, pairs in PAIRS.items()
    for pair in pairs
    for cid in pair
})

print("Categories:", all_categories)
print("Calibration images:", len(cal_ids))
print("Test images:", len(test_ids))
print("Reading matched detections in chunks...")

parts = {
    (cid, part): []
    for cid in all_categories
    for part in ("calibration", "test")
}

usecols = ["image_id", "prompt_id", "category_id",
           "score", "in_calibration", "label"]

for chunk_no, chunk in enumerate(
    pd.read_csv(CSV_PATH, usecols=usecols, chunksize=500_000), start=1
):
    chunk = chunk[
        (chunk["prompt_id"] == "base")
        & chunk["in_calibration"]
        & chunk["label"].notna()
        & chunk["category_id"].isin(all_categories)
    ]

    if chunk.empty:
        continue

    cal_mask = chunk["image_id"].isin(cal_set)
    test_mask = chunk["image_id"].isin(test_set)

    if not (cal_mask | test_mask).all():
        raise RuntimeError("Found selected detections outside the saved split.")

    for cid in all_categories:
        sub = chunk[chunk["category_id"] == cid]
        if sub.empty:
            continue

        for part, mask in (
            ("calibration", sub["image_id"].isin(cal_set)),
            ("test", sub["image_id"].isin(test_set)),
        ):
            selected = sub.loc[mask, ["image_id", "score", "label"]]
            if not selected.empty:
                parts[(cid, part)].append(selected.to_numpy(dtype=np.float64))

    if chunk_no % 5 == 0:
        print(f"  Processed {chunk_no} chunks...")


data = {}

for cid in all_categories:
    for part, image_ids in (
        ("calibration", cal_ids),
        ("test", test_ids),
    ):
        blocks = parts[(cid, part)]

        if blocks:
            arr = np.concatenate(blocks, axis=0)
        else:
            arr = np.empty((0, 3), dtype=np.float64)

        images = arr[:, 0].astype(np.int64)
        scores = arr[:, 1].astype(np.float64)
        labels = arr[:, 2].astype(np.float64)

        if len(scores) == 0:
            raise RuntimeError(
                f"No eligible detections: {CATEGORY_NAMES[cid]} / {part}"
            )

        index = ClusterIndex.build(images, image_ids)

        data[(cid, part)] = {
            "images": images,
            "scores": scores,
            "labels": labels,
            "index": index,
        }

        positives = int(labels.sum())
        negatives = len(labels) - positives

        print(
            f"{CATEGORY_NAMES[cid]:16s} {part:12s} "
            f"detections={len(labels):7d} "
            f"positive={positives:5d} negative={negatives:7d}"
        )

def make_platt():
    return PlattCalibrator(
        min_positives=MIN_POSITIVES,
        min_negatives=MIN_NEGATIVES,
        target_smoothing=TARGET_SMOOTHING,
        min_slope=MIN_SLOPE,
    )


def fit_and_predict(source_id, positions, target_scores):
    source = data[(source_id, "calibration")]

    idx = source["index"].gather(positions)

    model = make_platt()
    model.fit(
        source["scores"][idx],
        source["labels"][idx],
        context=f"negative control source={CATEGORY_NAMES[source_id]}",
    )

    return model.predict(target_scores), model


rng = np.random.default_rng(SEED)

point_rows = []
gap_rows = []
replicate_rows = []
parameter_rows = []

total_pairs = sum(len(v) for v in PAIRS.values())
pair_number = 0

for target_name, pair_list in PAIRS.items():
    for source_id, target_id in pair_list:
        pair_number += 1

        source_name = CATEGORY_NAMES[source_id]
        target_name_actual = CATEGORY_NAMES[target_id]

        print(
            f"\n[{pair_number}/{total_pairs}] "
            f"{source_name} -> {target_name_actual}"
        )

        source_cal = data[(source_id, "calibration")]
        target_cal = data[(target_id, "calibration")]
        target_test = data[(target_id, "test")]

        target_test_scores = target_test["scores"]
        target_test_labels = target_test["labels"]

        # Point estimates: fit on the complete calibration split.
        cal_positions = np.arange(len(cal_ids))
        test_positions = np.arange(len(test_ids))

        cross_pred, cross_model = fit_and_predict(
            source_id, cal_positions, target_test_scores
        )

        oracle_model = make_platt()
        oracle_model.fit(
            target_cal["scores"],
            target_cal["labels"],
            context=f"negative control oracle={target_name_actual}",
        )
        oracle_pred = oracle_model.predict(target_test_scores)

        uncal_pred = target_test_scores

        point = {
            "cross": all_metrics(cross_pred, target_test_labels, N_BINS),
            "oracle": all_metrics(oracle_pred, target_test_labels, N_BINS),
            "uncalibrated": all_metrics(uncal_pred, target_test_labels, N_BINS),
        }

        for condition, values in point.items():
            for metric, value in values.items():
                point_rows.append({
                    "source": source_name,
                    "target": target_name_actual,
                    "condition": condition,
                    "metric": metric,
                    "value": value,
                })

        parameter_rows.append({
            "source": source_name,
            "target": target_name_actual,
            "cross": cross_model.params(),
            "oracle": oracle_model.params(),
        })

        # Bootstrap: same image resamples for source and target,
        # and paired evaluation of cross/oracle/uncalibrated.
        boot = {
            condition: np.full((N_BOOTSTRAP, len(METRICS)), np.nan)
            for condition in ("cross", "oracle", "uncalibrated")
        }

        for b in range(N_BOOTSTRAP):
            cal_pos = resample_positions(rng, len(cal_ids))
            test_pos = resample_positions(rng, len(test_ids))

            try:
                cross_b, _ = fit_and_predict(
                    source_id, cal_pos, target_test_scores
                )

                # Target oracle uses the same resampled calibration images.
                target_cal_idx = target_cal["index"].gather(cal_pos)
                oracle_b_model = make_platt()
                oracle_b_model.fit(
                    target_cal["scores"][target_cal_idx],
                    target_cal["labels"][target_cal_idx],
                    context=f"bootstrap oracle={target_name_actual}",
                )
                oracle_b = oracle_b_model.predict(target_test_scores)

                # Apply the same test-image resample to all conditions.
                test_idx = target_test["index"].gather(test_pos)

                y_b = target_test_labels[test_idx]

                values = {
                    "cross": all_metrics(cross_b[test_idx], y_b, N_BINS),
                    "oracle": all_metrics(oracle_b[test_idx], y_b, N_BINS),
                    "uncalibrated": all_metrics(
                        target_test_scores[test_idx], y_b, N_BINS
                    ),
                }

                for condition, result in values.items():
                    boot[condition][b] = [
                        result[m] for m in METRICS
                    ]

            except Exception as exc:
                # Preserve failed replicate as NaN; report the count.
                if b == 0:
                    print("  First bootstrap failure:", repr(exc))

            if (b + 1) % 250 == 0:
                print(f"  Bootstrap: {b + 1}/{N_BOOTSTRAP}")

        # Store paired replicate values.
        for b in range(N_BOOTSTRAP):
            row = {
                "source": source_name,
                "target": target_name_actual,
                "replicate": b,
            }
            for condition in boot:
                for j, metric in enumerate(METRICS):
                    row[f"{condition}_{metric}"] = float(boot[condition][b, j])
            replicate_rows.append(row)

        # Paired differences and percentile confidence intervals.
        for reference in ("uncalibrated", "oracle"):
            for j, metric in enumerate(METRICS):
                point_diff = point["cross"][metric] - point[reference][metric]
                replicate_diff = (
                    boot["cross"][:, j] - boot[reference][:, j]
                )

                ci = percentile_ci(replicate_diff, point_diff, 0.95)

                gap_rows.append({
                    "source": source_name,
                    "target": target_name_actual,
                    "comparison": f"cross_minus_{reference}",
                    "metric": metric,
                    **ci,
                })

        print(
            "  Point estimates:",
            "cross adaptive ECE =", round(point["cross"]["adaptive_ece"], 6),
            "| oracle =", round(point["oracle"]["adaptive_ece"], 6),
            "| uncalibrated =", round(point["uncalibrated"]["adaptive_ece"], 6),
        )

# Save all outputs.
pd.DataFrame(point_rows).to_csv(
    OUT / "point_metrics.csv", index=False
)
pd.DataFrame(gap_rows).to_csv(
    OUT / "paired_gaps.csv", index=False
)
pd.DataFrame(replicate_rows).to_csv(
    OUT / "bootstrap_replicates.csv", index=False
)

(OUT / "calibrator_params.json").write_text(
    json.dumps(parameter_rows, indent=2),
    encoding="utf-8",
)

metadata = {
    "experiment": "cross-category negative control",
    "prompt_id": "base",
    "seed": SEED,
    "n_bootstrap": N_BOOTSTRAP,
    "confidence_level": 0.95,
    "bootstrap_unit": "image",
    "resample_calibration": True,
    "n_bins": N_BINS,
    "calibrator": "Platt",
    "min_positives": MIN_POSITIVES,
    "min_negatives": MIN_NEGATIVES,
    "target_smoothing": TARGET_SMOOTHING,
    "min_slope": MIN_SLOPE,
    "pairs": {
        target: [
            {
                "source_id": int(source),
                "source": CATEGORY_NAMES[source],
                "target_id": int(dest),
                "target": CATEGORY_NAMES[dest],
            }
            for source, dest in pair_list
        ]
        for target, pair_list in PAIRS.items()
    },
}

(OUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

print("\n========== COMPLETE ==========")
print("Output directory:", OUT)
print("Point metrics:", len(point_rows))
print("Paired gaps:", len(gap_rows))
print("Bootstrap rows:", len(replicate_rows))
