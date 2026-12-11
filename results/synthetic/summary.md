> **SYNTHETIC DATA.** These numbers come from a generated toy dataset with
> planted effects. They say nothing about real detectors and must not be
> reported as experimental evidence. They exist only to exercise the pipeline.

Inference mode: **synthetic_generator**

Candidate composition after matching (all prompt sets, all categories): 2240 tp, 4255 fp, 181 duplicate, 3 ignored (crowd).

# Calibration transfer summary

Mode: **contrasts** (relations included: synonym)
Bootstrap: 500 image-cluster replicates, 95% percentile CIs, calibration-set refitting = True.
Matching IoU 0.5, duplicate policy 'negative', evaluation cap: none.
Platt scaling (a > 0) is the primary calibration method; isotonic regression is secondary.
Metrics are detection-level (scored detections only). Adaptive ECE uses 15 equal-mass bins; it is **not** LaECE.

## Contrast `car__automobile` (target category 3, relation synonym)

### adaptive_ece on test images (lower is better)

| target | condition | method (role) | source | value [CI] |
|---|---|---|---|---|
| base | uncalibrated | none (baseline) | - | 0.1437 [0.1166, 0.1780] |
| base | oracle | platt (primary) | base | 0.0580 [0.0379, 0.0971] |
| base | oracle | isotonic (secondary) | base | 0.0641 [0.0307, 0.0902] |
| base | cross | platt (primary) | alt_car | 0.1717 [0.1319, 0.2360] |
| base | cross | isotonic (secondary) | alt_car | 0.1507 [0.0856, 0.2192] |
| alt_car | uncalibrated | none (baseline) | - | 0.1528 [0.1267, 0.1854] |
| alt_car | oracle | platt (primary) | alt_car | 0.0577 [0.0410, 0.1015] |
| alt_car | oracle | isotonic (secondary) | alt_car | 0.0537 [0.0263, 0.0817] |
| alt_car | cross | platt (primary) | base | 0.0975 [0.0642, 0.1385] |
| alt_car | cross | isotonic (secondary) | base | 0.1020 [0.0648, 0.1449] |

Transfer gap vs same-prompt oracle (adaptive_ece):

| target | condition | method | source | gap [CI] |
|---|---|---|---|---|
| base | cross | platt | alt_car | 0.1137 [0.0555, 0.1701] |
| base | cross | isotonic | alt_car | 0.0867 [0.0210, 0.1636] |
| alt_car | cross | platt | base | 0.0398 [-0.0198, 0.0826] |
| alt_car | cross | isotonic | base | 0.0483 [0.0016, 0.0991] |

### brier on test images (lower is better)

| target | condition | method (role) | source | value [CI] |
|---|---|---|---|---|
| base | uncalibrated | none (baseline) | - | 0.0944 [0.0785, 0.1116] |
| base | oracle | platt (primary) | base | 0.0727 [0.0528, 0.0957] |
| base | oracle | isotonic (secondary) | base | 0.0724 [0.0512, 0.1043] |
| base | cross | platt (primary) | alt_car | 0.1310 [0.0972, 0.1807] |
| base | cross | isotonic (secondary) | alt_car | 0.1145 [0.0754, 0.1811] |
| alt_car | uncalibrated | none (baseline) | - | 0.0964 [0.0781, 0.1179] |
| alt_car | oracle | platt (primary) | alt_car | 0.0583 [0.0404, 0.0802] |
| alt_car | oracle | isotonic (secondary) | alt_car | 0.0535 [0.0354, 0.0819] |
| alt_car | cross | platt (primary) | base | 0.0749 [0.0518, 0.1026] |
| alt_car | cross | isotonic (secondary) | base | 0.0775 [0.0520, 0.1177] |

Transfer gap vs same-prompt oracle (brier):

| target | condition | method | source | gap [CI] |
|---|---|---|---|---|
| base | cross | platt | alt_car | 0.0583 [0.0265, 0.1014] |
| base | cross | isotonic | alt_car | 0.0420 [0.0049, 0.1042] |
| alt_car | cross | platt | base | 0.0166 [-0.0072, 0.0397] |
| alt_car | cross | isotonic | base | 0.0240 [-0.0032, 0.0565] |

## Contrast `bicycle__push_bike` (target category 4, relation synonym)

### adaptive_ece on test images (lower is better)

| target | condition | method (role) | source | value [CI] |
|---|---|---|---|---|
| base | uncalibrated | none (baseline) | - | 0.1318 [0.1140, 0.1743] |
| base | oracle | platt (primary) | base | 0.0670 [0.0441, 0.1171] |
| base | oracle | isotonic (secondary) | base | 0.0766 [0.0290, 0.1017] |
| base | cross | platt (primary) | alt_bicycle | 0.0698 [0.0387, 0.1103] |
| base | cross | isotonic (secondary) | alt_bicycle | 0.0482 [0.0253, 0.0952] |
| alt_bicycle | uncalibrated | none (baseline) | - | 0.1142 [0.0991, 0.1645] |
| alt_bicycle | oracle | platt (primary) | alt_bicycle | 0.0476 [0.0402, 0.1178] |
| alt_bicycle | oracle | isotonic (secondary) | alt_bicycle | 0.0565 [0.0316, 0.1100] |
| alt_bicycle | cross | platt (primary) | base | 0.0399 [0.0452, 0.1154] |
| alt_bicycle | cross | isotonic (secondary) | base | 0.0759 [0.0330, 0.0967] |

Transfer gap vs same-prompt oracle (adaptive_ece):

| target | condition | method | source | gap [CI] |
|---|---|---|---|---|
| base | cross | platt | alt_bicycle | 0.0028 [-0.0474, 0.0406] |
| base | cross | isotonic | alt_bicycle | -0.0284 [-0.0543, 0.0434] |
| alt_bicycle | cross | platt | base | -0.0077 [-0.0339, 0.0406] |
| alt_bicycle | cross | isotonic | base | 0.0194 [-0.0507, 0.0469] |

### brier on test images (lower is better)

| target | condition | method (role) | source | value [CI] |
|---|---|---|---|---|
| base | uncalibrated | none (baseline) | - | 0.0829 [0.0686, 0.0986] |
| base | oracle | platt (primary) | base | 0.0646 [0.0476, 0.0847] |
| base | oracle | isotonic (secondary) | base | 0.0641 [0.0452, 0.0938] |
| base | cross | platt (primary) | alt_bicycle | 0.0672 [0.0470, 0.0945] |
| base | cross | isotonic (secondary) | alt_bicycle | 0.0633 [0.0428, 0.0950] |
| alt_bicycle | uncalibrated | none (baseline) | - | 0.0919 [0.0754, 0.1132] |
| alt_bicycle | oracle | platt (primary) | alt_bicycle | 0.0764 [0.0541, 0.1081] |
| alt_bicycle | oracle | isotonic (secondary) | alt_bicycle | 0.0746 [0.0522, 0.1107] |
| alt_bicycle | cross | platt (primary) | base | 0.0766 [0.0568, 0.1039] |
| alt_bicycle | cross | isotonic (secondary) | base | 0.0788 [0.0572, 0.1122] |

Transfer gap vs same-prompt oracle (brier):

| target | condition | method | source | gap [CI] |
|---|---|---|---|---|
| base | cross | platt | alt_bicycle | 0.0026 [-0.0097, 0.0188] |
| base | cross | isotonic | alt_bicycle | -0.0008 [-0.0241, 0.0191] |
| alt_bicycle | cross | platt | base | 0.0002 [-0.0126, 0.0105] |
| alt_bicycle | cross | isotonic | base | 0.0042 [-0.0137, 0.0219] |

## Detection quality on test images (separate from calibration)

Recall counts missed objects, which calibration metrics cannot see. In contrast mode,
`non_target_spillover_check` rows show whether changing one query altered other categories.

| unit | scope | target | condition | method | source | mAP@IoU | recall | missed GT | detections |
|---|---|---|---|---|---|---|---|---|---|
| car__automobile | target | base | uncalibrated | none | - | 0.6908 | 0.7353 | 27 | 214 |
| car__automobile | target | base | oracle | platt | base | 0.6908 | 0.7353 | 27 | 214 |
| car__automobile | target | base | oracle | isotonic | base | 0.6995 | 0.7353 | 27 | 214 |
| car__automobile | target | base | cross | platt | alt_car | 0.6908 | 0.7353 | 27 | 214 |
| car__automobile | target | base | cross | isotonic | alt_car | 0.6941 | 0.7353 | 27 | 214 |
| car__automobile | target | alt_car | uncalibrated | none | - | 0.6302 | 0.6765 | 33 | 261 |
| car__automobile | target | alt_car | oracle | platt | alt_car | 0.6302 | 0.6765 | 33 | 261 |
| car__automobile | target | alt_car | oracle | isotonic | alt_car | 0.6451 | 0.6765 | 33 | 261 |
| car__automobile | target | alt_car | cross | platt | base | 0.6302 | 0.6765 | 33 | 261 |
| car__automobile | target | alt_car | cross | isotonic | base | 0.6440 | 0.6765 | 33 | 261 |
| car__automobile | non_target_spillover_check | base | uncalibrated | none | - | 0.7307 | 0.7828 | 58 | 620 |
| car__automobile | non_target_spillover_check | alt_car | uncalibrated | none | - | 0.7307 | 0.7828 | 58 | 620 |
| bicycle__push_bike | target | base | uncalibrated | none | - | 0.7718 | 0.8118 | 16 | 196 |
| bicycle__push_bike | target | base | oracle | platt | base | 0.7718 | 0.8118 | 16 | 196 |
| bicycle__push_bike | target | base | oracle | isotonic | base | 0.7753 | 0.8118 | 16 | 196 |
| bicycle__push_bike | target | base | cross | platt | alt_bicycle | 0.7718 | 0.8118 | 16 | 196 |
| bicycle__push_bike | target | base | cross | isotonic | alt_bicycle | 0.7730 | 0.8118 | 16 | 196 |
| bicycle__push_bike | target | alt_bicycle | uncalibrated | none | - | 0.7469 | 0.8000 | 17 | 194 |
| bicycle__push_bike | target | alt_bicycle | oracle | platt | alt_bicycle | 0.7469 | 0.8000 | 17 | 194 |
| bicycle__push_bike | target | alt_bicycle | oracle | isotonic | alt_bicycle | 0.7579 | 0.8000 | 17 | 194 |
| bicycle__push_bike | target | alt_bicycle | cross | platt | base | 0.7469 | 0.8000 | 17 | 194 |
| bicycle__push_bike | target | alt_bicycle | cross | isotonic | base | 0.7540 | 0.8000 | 17 | 194 |
| bicycle__push_bike | non_target_spillover_check | base | uncalibrated | none | - | 0.7037 | 0.7570 | 69 | 638 |
| bicycle__push_bike | non_target_spillover_check | alt_bicycle | uncalibrated | none | - | 0.7037 | 0.7570 | 69 | 638 |
