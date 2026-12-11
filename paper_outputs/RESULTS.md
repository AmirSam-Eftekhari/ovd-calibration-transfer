# Results

## Experimental population

The experiment used all 5,000 images in the COCO 2017 validation set.
For each target category, 2,500 images were assigned to calibration and
2,500 to testing. The split was shared across prompt conditions.

The full inference run produced 27,470,676 scored detections across six
prompt sets. This is a sum across prompt-set evaluations, not a count of
unique images. All reported calibration metrics are detection-level
metrics under the independent class-query proposal-scoring protocol.

## Primary analysis: cross-category versus lexical transfer

The primary comparison evaluates lexical transfer and two cross-category
source transfers on the same canonical target test population. Differences
are defined as:

cross-category adaptive ECE minus lexical-transfer adaptive ECE.

Positive differences indicate higher adaptive ECE for cross-category
transfer and therefore favor lexical transfer on this metric.

The analysis contains ten target/source contrasts: two cross-category
sources for each of five target categories. It uses 10,000 paired
image-cluster bootstrap replicates with calibration refitting. The primary intervals are 99.5% percentile intervals, corresponding to
the per-contrast level in a nominal 95% Bonferroni procedure for ten
comparisons.
Because the ten-contrast family was selected after inspecting the results,
the analysis is exploratory rather than confirmatory. The nominal Bonferroni
adjustment does not eliminate potential selection bias from this post hoc
family definition.

Four of the ten contrasts have intervals entirely above zero:
- car, book;
- car, dining_table;
- couch, cup;
- tv, keyboard.

The other six intervals include zero. Thus, the primary analysis provides
evidence of higher adaptive ECE for cross-category transfer in four
specific contrasts, but does not establish a consistent advantage across
all targets or source categories. Intervals containing zero do not
establish equivalence.

The full numerical results are provided in
`results/release/matched_transfer_comparison/primary_bonferroni_intervals.csv`.
Point estimates and the paired bootstrap distribution are provided in
the accompanying CSV files.

## Prevalence-informed sensitivity analysis

A separate analysis adjusts the source Platt intercept using the observed
target calibration detection prevalence. It uses 10,000 bootstrap
replicates and reports 95% percentile intervals.

Seven of the ten cross-category-minus-lexical adaptive-ECE contrasts
have intervals entirely above zero. These are book and dining_table sources for car,
wine_glass source for motorcycle, cup and bowl sources for couch, and keyboard and traffic_light sources for tv.
The remaining three intervals include zero: boat source for motorcycle and
spoon and fork sources for cell_phone.

These results are conditional on a target-prevalence-informed adjustment.
The target prevalence is estimated using target calibration labels, so
this is not a label-free transfer procedure. The adjustment also assumes
class-conditional score distributions remain invariant between source
and target. It is therefore a diagnostic sensitivity analysis, not the
primary result and not evidence that prevalence adjustment will work
without target calibration labels.

The full results are in
`results/release/prevalence_sensitivity/adjusted_primary_adaptive_ece.csv`.
The analysis metadata documents the adjustment and its assumptions.

## Interpretation

The primary matched comparison offers limited, category-dependent
evidence that lexical-source calibration can yield lower adaptive ECE
than calibration transferred from the selected cross-category sources.
The effect is not uniform: six of ten multiplicity-adjusted intervals
include zero.

The prevalence-informed sensitivity analysis shows a stronger pattern
in the evaluated contrasts, but it uses target calibration labels and
must not be described as label-free transfer. Neither analysis establishes
universal superiority of lexical transfer.

## Scope and limitations

All findings are restricted to the evaluated OWLv2 checkpoint, COCO
2017 validation images, five target categories, selected lexical prompts,
selected cross-category source classes, and independent class-query
proposal-scoring protocol. The protocol does not use NMS or cross-class
maximum-score selection and is not the standard post-processed OWLv2
detector. These results are not standard COCO detection AP or mAP.

Adaptive ECE depends on binning. Brier score and NLL reflect both
calibration and other aspects of probabilistic prediction. The selected
lexical pairs may not be semantically interchangeable in every context.
The cross-category source classes are not a representative sample of
all possible source classes. The findings should not be generalized
beyond the evaluated conditions without further experiments.
