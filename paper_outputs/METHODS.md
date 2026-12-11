# Methods

## Research question and design

We investigate whether calibration fitted using an alternative lexical prompt
for a target category transfers more effectively than calibration fitted
using a different source category. The primary comparison evaluates both
transfer conditions on the same canonical target test population.

The study covers five COCO categories: car, motorcycle, couch, tv, and
cell_phone. Each target has one manually selected alternative lexical prompt:
automobile, motorbike, sofa, television, and mobile_phone, respectively.
Prompts use the template "a photo of {expression}".

For each target, we compare:
1. Lexical transfer: Platt calibration fitted using the alternative prompt
   for the same intended category.
2. Cross-category transfer: Platt calibration fitted using each of two
   selected source categories, evaluated separately.
3. Same-prompt oracle: Platt calibration fitted on the target category's
   own calibration split, used as a reference.
4. Uncalibrated target scores.

The two cross-category sources per target were carried over from the
existing negative-control experiment. They are not described as
pre-registered or semantically unrelated. Each source is evaluated
separately; the two sources are not pooled.

## Dataset and model

Experiments use all 5,000 images in the COCO 2017 validation set and the
google/owlv2-base-patch16-ensemble checkpoint. The detector is not
fine-tuned. We study post-hoc calibration of scores produced by this
checkpoint under the specified inference protocol.

## Inference protocol

We use independent class-query scoring. Each image query is scored
independently against each category, using the sigmoid of the corresponding
class logit and the query's predicted box. The same query box may therefore
contribute candidate detections to more than one category.

The protocol does not apply cross-class maximum-score selection, NMS, or a
per-image detection cap. Inference uses a score threshold of 0.01.
Consequently, this is class-conditional proposal scoring, not the standard
post-processed OWLv2 detection pipeline.

The full inference run covers 5,000 unique images and six prompt sets,
producing 27,470,676 scored detections across those prompt-set evaluations.
This total is a sum across prompt sets, not a count of unique detections
or unique images.

## Matching and binary labels

Within each (image, category) group, detections are processed in descending score order, with ties preserving the original detection order. Each detection is matched to the unmatched non-crowd ground-truth box with the highest IoU, provided that IoU is at least 0.5. Ties between ground-truth boxes are resolved by selecting the lowest ground-truth index. Each non-crowd ground-truth box can be matched at most once.

If no unmatched ground-truth box qualifies, a detection overlapping an already matched non-crowd box at or above the IoU threshold is classified as a duplicate. Otherwise, crowd overlap is checked using intersection over detection area (IoA), with the same 0.5 threshold. Detections matching crowd regions are ignored and excluded from calibration metrics.

True positives receive label 1. Unmatched detections and duplicates receive label 0 under the configured negative duplicate policy. Missed ground-truth objects have no corresponding scored detection and therefore do not enter detection-level calibration metrics.

## Data split and calibration

The 5,000 images are divided into disjoint calibration and test subsets,
with 2,500 images in each. The split is shared across prompt conditions.
Calibration mappings are fitted only on calibration-image detections and
evaluated only on test-image detections.

The primary calibrator is global Platt scaling, fitted as p = sigmoid(a * logit(score) + b). The slope is constrained to a >= 10^-3, while the intercept is unconstrained. Parameters are estimated by minimising the smoothed binary logistic loss using L-BFGS-B. Target smoothing follows Platt's smoothed-target formulation: positive examples receive target (N_positive + 1)/(N_positive + 2), and negative examples receive target 1/(N_negative + 2).

A fit requires at least 20 positive and 20 negative calibration detections. Isotonic regression is used as a secondary calibration method. The matched comparison evaluates lexical and cross-category transfer on the same canonical target test population.

## Metrics

We report four detection-level metrics:

- Brier score: mean squared difference between predicted probability
  and binary outcome.
- Adaptive expected calibration error (ECE): 15 equal-mass bins.
- Equal-width ECE: 15 equal-width bins over [0, 1].
- Binary negative log-likelihood (NLL), with probability clipping.

Lower values indicate better performance. Brier score and NLL reflect
both calibration and other aspects of probabilistic prediction; they are
not interpreted as pure calibration-only measures. ECE is binning-dependent.
The adaptive ECE reported here is not localisation-aware ECE.

## Bootstrap uncertainty and multiplicity

The matched comparison uses 10,000 paired image-cluster bootstrap
replicates (seed 20261211). Calibration and test images are resampled
separately with replacement. Within each replicate, all calibration
mappings are refitted using the same resampled calibration-image positions,
and all conditions are evaluated on the same resampled test-image positions.
This shared resampling preserves pairing across conditions. No bootstrap
replicates failed.

For the ten cross-category-minus-lexical adaptive-ECE contrasts, we report
99.5% percentile intervals. This is the per-contrast confidence level
corresponding to a nominal 95% Bonferroni family-wise confidence level
for a prespecified family of ten contrasts. However, this family was
selected after inspection of the results and was not prespecified.
The analysis is therefore exploratory, not confirmatory; the nominal
Bonferroni adjustment does not eliminate selection bias from post hoc
family definition. Positive differences mean higher adaptive ECE
for cross-category transfer and therefore favor lexical transfer on
this metric. Intervals containing zero are inconclusive and do not
establish equivalence.

## Prevalence-informed sensitivity analysis

A separate sensitivity analysis applies a target-prevalence-informed
intercept adjustment:

b_adj = b_source + logit(pi_target) - logit(pi_source).

The prevalence estimate is calculated from eligible target calibration
detection labels. This analysis therefore uses target calibration labels
and is not label-free transfer. It is diagnostic and relies on a
label-shift assumption: class-conditional score distributions are assumed
invariant between source and target.

This analysis uses 10,000 bootstrap replicates and reports 95% percentile
intervals. It is secondary and is not substituted for the primary
matched comparison or its multiplicity-adjusted intervals.

## Scope and limitations

The study evaluates one OWLv2 checkpoint, five selected lexical pairs,
one COCO validation dataset, one prompt template, and a custom
class-conditional proposal-scoring protocol without NMS or a detection
cap. The results do not establish performance for standard post-processed
OWLv2 detections, standard COCO AP, other detectors, or arbitrary prompt
paraphrases.

The lexical pairs were manually selected and are not guaranteed to be
universally interchangeable. The source categories in the cross-category
conditions are selected experimental sources, not a representative sample
of all possible source categories. Findings are limited to the evaluated
conditions and should not be interpreted as causal or universal claims.
