# Lexical Prompt-Conditioned Calibration Transfer in Open-Vocabulary Object Detection

Research code and experimental outputs for studying calibration transfer between alternative lexical prompts and selected cross-category sources in open-vocabulary object detection.

## Research question

Does calibration fitted on an alternative lexical prompt for the same intended category transfer more effectively than calibration fitted on a different source category?

## Experimental setup

- Detector: `google/owlv2-base-patch16-ensemble`
- Dataset: COCO 2017 validation (5,000 images)
- Target categories: car, motorcycle, couch, tv, cell_phone
- Alternative prompts: automobile, motorbike, sofa, television, mobile_phone
- Primary calibration: global Platt scaling
- Secondary calibration: isotonic regression
- Split: 2,500 calibration images and 2,500 test images
- Primary uncertainty analysis: 10,000 paired image-cluster bootstrap replicates with calibration refitting

The evaluation uses independent class-query proposal scoring. It does not apply cross-class maximum-score selection, NMS, or a per-image detection cap. Reported metrics are detection-level calibration metrics under this custom protocol, not standard COCO AP or mAP.

## Main findings

The primary matched comparison evaluates lexical-source and two selected cross-category calibration transfers on the same canonical target test population.

- Ten cross-category-minus-lexical adaptive-ECE contrasts were evaluated.
- Four of ten Bonferroni-adjusted 99.5% intervals were entirely above zero.
- Six intervals included zero.

These results provide category-dependent evidence, not a universal lexical-transfer advantage.

A secondary prevalence-informed sensitivity analysis found seven of ten 95% intervals entirely above zero. It uses target calibration labels and assumes class-conditional score distributions remain invariant; it is not label-free transfer.

See [Methods](paper_outputs/METHODS.md), [Results](paper_outputs/RESULTS.md), and [Research Package](paper_outputs/PACKAGE_README.md).

## Repository structure

- `ovd_calib/` — calibration, inference, matching, metrics, bootstrap, and data pipeline.
- `configs/` — experiment configuration files.
- `tests/` — automated tests.
- `run_matched_transfer_comparison.py` — matched primary comparison.
- `run_prevalence_sensitivity.py` — prevalence-informed sensitivity analysis.
- `run_negative_control.py` — cross-category negative-control analysis.
- `results/release/` — selected compact results and metadata.
- `paper_outputs/` — methods, results, references, and manuscript-supporting files.

## Installation

Python 3.10 or newer is required.

Install package and test dependencies:

```bash
python -m pip install -e ".[test]"
```
For model inference dependencies:

    python -m pip install -e ".[inference]"

Run tests:

    python -m pytest

## Limitations

The study covers five COCO categories and one OWLv2 checkpoint under a specific scoring protocol. Results should not be generalized to all categories, models, or standard object-detection evaluation pipelines. The prevalence-informed analysis additionally relies on target calibration labels and a label-shift assumption.

## Reproducibility

Compact result tables, metadata, and selected analysis outputs are provided under results/release/. Raw COCO data, SQLite databases, and large intermediate detection files are not included.

## Statistical interpretation caveat

The ten-contrast family was selected after inspection of the results
and was not prespecified. Accordingly, the analysis is exploratory,
not confirmatory. The nominal Bonferroni adjustment does not remove
selection bias arising from this post hoc family definition.
