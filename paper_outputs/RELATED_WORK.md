# Related Work

## Open-vocabulary detection and query-dependent confidence

Open-vocabulary object detection (OVD) enables object localization through
natural-language queries rather than a fixed detector vocabulary. OWLv2
extends this paradigm through large-scale self-training and an objectness-aware
detection architecture (Minderer et al., 2023). An important practical caveat
is that OWLv2 confidence scores are not intended to be compared directly
across text queries. Its model documentation notes that cross-query
calibration is encouraged for seen queries during training, whereas scores
for unseen queries are not necessarily calibrated. This motivates studying
whether a post-hoc calibration mapping can be transferred between alternative
wordings of the same intended category.

## Lexical sensitivity in open-vocabulary detection

Thakur and Singhal (2026) introduce LexiDet-OVD, a benchmark for lexical
sensitivity in OVD. Their study evaluates semantically equivalent,
conditional, and broader prompts across multiple detector families and
datasets. It examines changes in detection performance, localization,
agreement, and confidence variance, and evaluates prompt aggregation
strategies. This work establishes lexical sensitivity as an active research
problem and makes it inappropriate to claim that the present study is the
first to investigate prompt wording effects in OVD.

The present study addresses a narrower and different question: whether a
post-hoc probability mapping fitted using one selected lexical realization
can be applied to another realization of the intended category. Thus,
LexiDet-OVD studies the behavior and robustness of detections across prompt
variants, whereas this study evaluates calibration transfer between
prompt variants. The protocols also differ: the present experiment uses
independent class-query proposal scoring without NMS, so numerical results
should not be compared directly with standard post-processed detection
benchmarks.

## Calibration transfer in object detection

Mohan et al. (2026) study confidence calibration in one-shot object detection
using a base-class temperature as an anchor for novel classes. Their
approach transfers calibration information across class partitions under
few-shot constraints and evaluates fixed post-NMS detections. The transfer
axis is therefore base-to-novel class generalization, rather than transfer
between alternative text prompts for the same intended category.

Su et al. (2026) propose Geometry-aware Open-Set Reliability Calibration
(GORC) for frozen open-vocabulary detectors. Their method combines
class-conditioned confidence with geometric information to improve
known-versus-unknown acceptance decisions. This is closely related to
reliability assessment in frozen OVD systems, but it addresses open-set
acceptance and geometry-aware rejection rather than synonym-prompt
calibration transfer.

These studies show that calibration and reliability in modern detectors
are receiving direct attention. They also define important neighboring
problems against which prompt-level calibration transfer should be
positioned. The present study does not claim to introduce calibration
transfer in object detection generally.

## Positioning of the present study

The intended contribution is an empirical investigation of post-hoc
calibration transfer across selected lexical alternatives in an OVD model.
Its primary comparison evaluates Platt calibration transferred from an
alternative lexical prompt against calibration transferred from two
selected cross-category sources, using the same canonical target test
population. Uncalibrated scores and same-prompt Platt calibration serve
as additional reference conditions. The scope is deliberately limited to
five selected prompt pairs, one OWLv2 checkpoint, one dataset, one prompt
template, and an independent class-query proposal-scoring protocol.
The experiment therefore provides evidence about this particular transfer
setting, not a general guarantee that calibration transfers across
arbitrary paraphrases, classes, detectors, or standard detection pipelines.

## References cited in this section

- Minderer et al. (2023), Scaling Open-Vocabulary Object Detection.
- Thakur and Singhal (2026), LexiDet-OVD: Benchmarking Lexical Sensitivity
  in Open-Vocabulary Object Detection.
- Mohan et al. (2026), Confidence calibration of one-shot object detectors
  using base class temperature transfer.
- Su et al. (2026), Lightweight open-set reliability calibration for frozen
  open-vocabulary object detectors.
