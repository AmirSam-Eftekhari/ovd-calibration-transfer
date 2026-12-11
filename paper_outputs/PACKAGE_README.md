# Research Package

## Project
Lexical Prompt–Conditioned Calibration Transfer in Open-Vocabulary Object Detection

This package contains the current methods and results summary, selected
analysis outputs, and references.

## Main analysis
The primary analysis compares lexical-source Platt calibration with two
selected cross-category source transfers for each of five COCO target
categories. All conditions are evaluated on the same canonical target
test population.

The primary comparison uses 10,000 paired image-cluster bootstrap
replicates with calibration refitting. Ten cross-category-minus-lexical
adaptive-ECE contrasts are evaluated using Bonferroni-adjusted 99.5%
percentile intervals.

Four of ten primary intervals are entirely above zero. The other six
include zero. The evidence is therefore category- and source-dependent;
it does not establish a universal lexical-transfer advantage.

## Sensitivity analysis
A separate prevalence-informed intercept adjustment uses target
calibration detection labels and assumes class-conditional score
distributions remain invariant between source and target.

Seven of ten sensitivity-analysis intervals are entirely above zero.
This is a secondary, label-informed analysis and must not be described
as label-free transfer.

## Important methodological scope
The experiments use OWLv2 on COCO 2017 validation images under a custom
independent class-query proposal-scoring protocol. The protocol does not
apply NMS, cross-class maximum-score selection, or a per-image detection
cap. The reported metrics are detection-level calibration metrics, not
standard COCO AP or mAP.

## Files
- `METHODS.md`: experimental design and methodology.
- `RESULTS.md`: primary and sensitivity-analysis findings.
- `RELATED_WORK.md`: literature context.
- `REFERENCES.bib`: bibliography.
- `results/release/`: selected compact numerical outputs and metadata.

Raw COCO data, SQLite databases, and the multi-gigabyte matched-detection
table are not included in this package.

## Interpretation
The findings are limited to the evaluated checkpoint, dataset, target
categories, prompt pairs, source categories, and inference protocol.
They should not be generalized to arbitrary prompts, detectors, or
standard post-processed object-detection pipelines.

## Statistical interpretation caveat

The ten-contrast family was selected after inspection of the results
and was not prespecified. Accordingly, the analysis is exploratory,
not confirmatory. The nominal Bonferroni adjustment does not remove
selection bias arising from this post hoc family definition.
