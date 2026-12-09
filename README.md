# ovd-calib-transfer (v0.4.2)

**Research question (unchanged).** Does confidence calibration transfer across
semantically equivalent but lexically different prompts in open-vocabulary
object detection (OVD)?

**Main design (v0.3).** The main experiment uses *isolated contrasts*. Each
contrast changes the prompt of exactly **one** category, using the same
template, and keeps every other category prompt identical, e.g.

    "a photo of a car"   vs   "a photo of an automobile"

A calibrator fitted on the canonical prompt's detections of that category is
applied to the alternate prompt's detections of the same category, and the
reverse. Each transfer is compared against a same-prompt oracle and against no
calibration. Platt scaling is the **primary** calibration method; isotonic
regression is a **secondary** analysis. Uncertainty comes from an
image-cluster bootstrap that refits the calibrators in every replicate.

> **Status (what is and is not evidenced by this repository).**
> - The evaluation pipeline is implemented and tested on synthetic data.
> - The OWLv2 inference logic (both modes) is tested with **mocked** logits,
>   boxes, processor and model objects only.
> - The automated suite and the development sandbox have **never executed the
>   real OWLv2 model** (no PyTorch, GPU or network there). Two opt-in tests for it
>   exist (`tests/test_inference_real.py`, §7) and are skipped by default.
>   This repository contains no detections file or run manifest from a real
>   model run. If you have run OWLv2 elsewhere, that run is not documented here
>   until its `detections*.json` meta / `run_manifest.json` are added.
> - No results on real detectors or real data are included or claimed. The
>   synthetic outputs contain planted effects and are not evidence of anything
>   about calibration transfer, significance, novelty or publication readiness.

## Inference modes (new in v0.4.0)

`python -m ovd_calib infer` requires an explicit `--inference-mode` (no default,
so modes are never mixed silently). The mode is stored in the detections
`meta.inference_mode`, and `run` refuses files without it.

| mode | what a "detection" is | use |
|---|---|---|
| `independent_class_queries` | every (image query, class) pair is its own candidate: `score = sigmoid(logit[q, c])`, the query's box, **no max over classes, no NMS**. A query can be a candidate for several classes. | **main lexical calibration-transfer experiment** |
| `max_class_postprocess` | Hugging Face `post_process_object_detection`: each box keeps only its highest-scoring class | original behaviour, backward comparison only |

**Why.** With the max over classes, changing the prompt of class A can change
which boxes class B receives (cross-class competition), a confound for a
lexical-contrast experiment. In `independent_class_queries` the scores and boxes
of class B depend only on column B of the model's `logits` and on `pred_boxes`.
Tests check exactly this: changing class A's logits column changes nothing for
any other class (`tests/test_independent.py`).

**What it is not.** `independent_class_queries` evaluates **class-conditional
proposal scoring**. It is not the conventional, mutually exclusive
post-processed OWLv2 detector, and its recall / mAP are proposal-level numbers,
not COCO detection AP. They must not be compared with published COCO or
OWLv2 results.

Implementation (`ovd_calib/independent.py`): finite-value checks → per-class
sigmoid → `score > threshold` (strict, as in HF) → padding-aware scaling by
`max(height, width)` (the convention checked against HF; before any inference `run_owlv2` compares
our conversion with the real HF post-processing function on constructed single-class tensors — a sanity guard, not a
comparison on real-model outputs) →
degenerate / outside-image checks → optional per-image, per-category top-k.
It is vectorised over queries and classes; the only loop is over class chunks
(`--class-chunk-size`), which changes memory use but not results (tested). On
random float32 logits of OWLv2-base size (3600 queries × 80 classes) the
function takes about 0.015 s per image in this CPU-only sandbox (a
synthetic timing, not a model run). Candidate counts grow with the number of
classes and with a low threshold: at threshold 0 nearly all 288,000 pairs per
image survive, so the output JSON becomes very large. Raise `--score-threshold`
or use `--top-k-per-category` if that happens. Candidates are never dropped
silently: all counts are in `meta.filter_stats`.

### Matching and evaluation under independent candidates
`matching.py` already matched per `(prompt_id, image_id, category_id)` against
ground truth of that class only, so a candidate for class A can never match or
consume a ground-truth object of class B (tested, including the case where the
same query box is a candidate for both classes). Audit findings:
- **Unchanged and still valid:** one-to-one greedy matching, crowd handling,
  duplicate policy, image-level split, cluster bootstrap with refitting,
  calibration metrics, separate recall / AP.
- **Performance:** most (image, class) groups have no ground truth in
  independent mode. A fast path now labels those groups false positive without
  the per-detection loop (identical results, tested).
- **Assumptions that no longer hold:**
  1. *One box, one class.* The same box now appears under several classes, so
     candidates of different classes in one image are dependent. Contrast mode
     uses only the target class, and the bootstrap resamples whole images, so
     inference stays valid, but pooled all-category analyses (`prompt_sets`
     mode) mix correlated classes.
  2. *Few candidates per object.* OWLv2 proposals are not NMS-filtered, so one
     object typically has many overlapping candidates above a low threshold. With
     `duplicate_policy: negative` all but the best-scoring one are labelled 0,
     so the calibration target becomes "is this the top-scoring match at
     IoU ≥ τ", and negatives are dominated by duplicates. Run
     `duplicate_policy: exclude` as a sensitivity analysis and report both.
     `summary.md` reports the tp / fp / duplicate composition.
  3. *Evaluation caps.* A per-category cap changes the calibrated population;
     keep it disabled for calibration experiments.
  4. *Spill-over check.* In independent mode non-target categories should be
     identical across the two prompt sets by construction; differences can only
     come from floating-point nondeterminism of the model (not tested here).

See `CHANGELOG.md` for all changes. v0.3.0 review fixes:

### Changes in v0.3.0 (fixes from independent review)
| # | issue | fix |
|---|---|---|
| 1 | OWLv2 `target_sizes=(side, side)` | Now passes the original `(height, width)`, as in the official HF usage. A runtime guard (`verify_padding_aware_postprocess`) aborts if the installed transformers post-processing does not rescale padding-aware. Boxes are **not clipped**: boxes in the padding area are dropped, boxes crossing the border are kept unchanged, and both are counted. |
| 2 | global top-k caps | Caps are now **per image, per category** (COCOeval `maxDets` convention) at inference (`top_k_per_category`) and at evaluation (`max_dets_per_image_category`). They are identical for all prompt sets, can be disabled (`null` / `--no-cap`), and are recorded per prompt set in the manifest. |
| 3 | prompt sets could change all categories | Adds a contrast manifest that is validated so exactly one category differs, both prompts are the same template, and every contrast declares a lexical relation and a justification. Only `synonym` contrasts enter the main analysis by default. |
| 4 | Platt slope could be negative | Bound-constrained L-BFGS-B with `a ≥ platt_min_slope > 0`. `at_lower_bound` is recorded for every fit. |
| 5 | `max_images` took the first ids | Seeded random sample without replacement, sorted before inference. |
| 6 | no inference tests | Mocked processor/model tests are kept separate from the opt-in real-model test. |

A note on fix 1, for accuracy. In the transformers source checked during
development (`Owlv2ImageProcessor._scale_boxes`), boxes are multiplied by
`max(height, width)`. So with *current* releases, the old `(side, side)`
argument gave numerically the same boxes as `(height, width)`. With older,
non-padding-aware releases, `(height, width)` would give wrong boxes for
non-square images. That is why the runtime guard exists: it checks the
behaviour actually installed, instead of relying on a version number.

---

## 1. Installation

Python ≥ 3.10. Developed and tested with Python 3.13.18 on Linux.

```bash
cd ovd-calib-transfer
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # core + pytest (pinned, tested versions)
pip install -r requirements-inference.txt             # OPTIONAL: torch/transformers/pillow (needed only for `infer` and the real-model tests)
```

## 2. Quick start (no GPU, no downloads)

```bash
python -m pytest -q                                              # all tests (the 2 opt-in real-model tests are skipped)
python -m ovd_calib validate --config configs/synthetic.yaml
python -m ovd_calib run      --config configs/synthetic.yaml                 # main: isolated contrasts
python -m ovd_calib run      --config configs/synthetic_prompt_sets.yaml     # exploratory: whole prompt sets
python -m ovd_calib run      --config configs/synthetic_independent.yaml     # end to end, independent_class_queries (MOCK model)
cat results/synthetic/summary.md
```

The synthetic data in `data/synthetic/` is deterministic. Regenerating it
gives byte-identical files:
`python -m ovd_calib make-synthetic --out data/synthetic --n-images 400 --seed 0`.

## 3. 50-image COCO pilot with real OWLv2 (do not start with the full set)

Prerequisites: an NVIDIA GPU, `pip install -r requirements-inference.txt`, and
COCO val2017 downloaded **by you** (the repository does not download data):
`data/coco/annotations/instances_val2017.json` and `data/coco/val2017/*.jpg`.

```bash
# 0. Verify the real-model path first (downloads OWLv2; opt-in tests, not run in development)
OVD_RUN_REAL_MODEL=1 python -m pytest -v tests/test_inference_real.py

# 1. Build prompts.json + contrasts.json from the proposed pilot spec (REVIEW and edit
#    configs/coco_pilot_contrast_spec.json first: relations/justifications are claims, not verified)
python -m ovd_calib make-coco-prompts \
    --coco data/coco/annotations/instances_val2017.json \
    --spec configs/coco_pilot_contrast_spec.json --out-dir data/coco_pilot

# 2. Inference on a seeded random sample of 50 images, independent class queries, no cap
python -m ovd_calib infer --inference-mode independent_class_queries \
    --ground-truth data/coco/annotations/instances_val2017.json \
    --prompts data/coco_pilot/prompts.json --contrasts data/coco_pilot/contrasts.json \
    --image-dir data/coco/val2017 --out data/coco_pilot/detections_independent.json \
    --score-threshold 0.01 --no-cap --max-images 50 --seed 0

# 3. Validate inputs + provenance, then run the evaluation
python -m ovd_calib validate --config configs/coco_pilot_template.yaml
python -m ovd_calib run      --config configs/coco_pilot_template.yaml
less results/coco_pilot_independent/summary.md

# 4. (optional) original mode on the SAME images/prompts for backward comparison
python -m ovd_calib infer --inference-mode max_class_postprocess \
    --ground-truth data/coco/annotations/instances_val2017.json \
    --prompts data/coco_pilot/prompts.json --contrasts data/coco_pilot/contrasts.json \
    --image-dir data/coco/val2017 --out data/coco_pilot/detections_maxclass.json \
    --score-threshold 0.01 --top-k-per-category 100 --max-images 50 --seed 0
sed -e 's#detections_independent#detections_maxclass#' \
    -e 's#coco_pilot_independent#coco_pilot_maxclass#' \
    -e 's#inference_mode: independent_class_queries#inference_mode: max_class_postprocess#' \
    configs/coco_pilot_template.yaml > configs/coco_pilot_maxclass.yaml
python -m ovd_calib run --config configs/coco_pilot_maxclass.yaml
```

What to inspect before anything larger:
- `data/coco_pilot/detections_independent.json → meta`: `inference_mode`,
  `transformers_version`, `torch_version`, `filter_stats`, `prompt_texts`.
  Check the candidate counts, and the JSON size if you lowered the threshold.
- A few images with boxes drawn on them (landscape and portrait). The
  scaling guard passed if inference started; it is not a substitute for looking.
- `results/coco_pilot_independent/skipped.json` and `calibration_population.csv`.
  With 50 images most contrasts will have few positives. The pilot config
  lowers `min_positives` / `min_negatives` to 5 **only to exercise the
  pipeline**. Do not interpret pilot numbers.
- `matched_detections.csv`: the tp / fp / duplicate balance (see the
  duplicate-policy note above).
- If `validate` reports degenerate COCO ground-truth boxes (w or h ≤ 0), that
  is a real property of the file. The pipeline refuses to drop them silently;
  decide on an explicit policy.

Known cost: the model is run once per prompt set per image (5 prompt sets × 50
images = 250 forward passes in the pilot); image features are not shared across
prompt sets.

## 4. Data formats (JSON)

### 4.1 Ground truth
This is the COCO format. Fields read:
- `images[].{id,file_name}`
- `categories[].{id,name}`
- `annotations[].{id,image_id,category_id,bbox,iscrowd}`

`bbox` is `[x, y, w, h]` with `w, h > 0`.

### 4.2 Prompt sets
`{"prompt_sets": [{"id": "base", "category_prompts": {"3": "a photo of a car", ...}}, ...]}`

Every prompt set must give a prompt for every category.

### 4.3 Detections
```json
{"meta": {"inference_mode": "independent_class_queries", "image_ids": [...], "prompt_ids": [...],
          "category_order": [...], "prompt_texts": {"base": {"3": "a photo of a car", ...}},
          "score_threshold": 0.01, "cap_policy": "none", "top_k_per_category": null,
          "filter_stats": {...}, "model_name": "...", "transformers_version": "...",
          "torch_version": "...", "sampling_seed": 0},
 "detections": [{"image_id": 1, "prompt_id": "base", "category_id": 3,
                 "bbox": [x, y, w, h], "score": 0.83, "query_index": 17}]}
```
`meta.image_ids` lists every image the detector was run on, including images
with no detections. Extra `meta` keys are copied into the run manifest.
`query_index` (optional) is the OWLv2 image-query index, for audit.
`run` / `validate` check the provenance of `meta` (`ovd_calib/provenance.py`): known
`inference_mode`; for real runs, model, processor, library versions, seed,
threshold and cap policy; the same class order for all prompt sets; prompt texts
equal to `prompts.json`; and a `filter_stats` key set matching the mode (which
catches hand-merged files). `experiment.inference_mode` in the config can
require one specific mode.

### 4.4 Contrast manifest
```json
{"contrasts": [{"contrast_id": "car__automobile",
                "canonical_prompt_set": "base", "alternate_prompt_set": "alt_car",
                "target_category_id": 3,
                "canonical_expression": "a car", "alternate_expression": "an automobile",
                "template": "a photo of {expression}",
                "relation": "synonym",
                "justification": "standard dictionary synonyms for a passenger motor vehicle"}]}
```
These checks raise a `ValidationError`, with every problem listed:
- The two prompt sets must differ in **exactly** `target_category_id`. Any other
  differing category is an error, and so is an unchanged target.
- Both target prompts must equal `template` with the declared expression in
  place of `{expression}`. The template must contain the placeholder exactly
  once.
- Every field must be present; unknown fields are rejected.
- `relation` must be one of `synonym`, `spelling_variant`, `near_synonym`,
  `hyponym`, `hypernym` or `other`, and `justification` must be non-empty.
- Expressions must differ, contrast ids must be unique, and the same prompt-set
  pair and category cannot appear twice.

The article goes with the expression ("a car" / "an automobile") because it
depends on the noun. The rest of the template is identical.

**Relations policy.** Only relations listed in `experiment.include_relations`
(default `[synonym]`) enter the analysis. A narrower concept ("puppy" for dog,
a `hyponym`) or a broader one is **not** treated as a synonym unless you list
its relation explicitly. Excluded contrasts are written to
`run_manifest.json → contrasts.excluded_by_relation`. They are never dropped
silently.

### Validation behaviour
- Nothing is silently dropped or repaired.
- Malformed inputs raise `ValidationError` and list up to 20 problems, with the
  total count.
- Config errors (unknown keys, wrong types, invalid values) raise `ConfigError`.
- The CLI exits with code 2 on either error.

## 5. Methodology

### 5.1 Matching
Matching is COCO-style, greedy and one-to-one, per (prompt set, image, category):
- Detections are taken in descending score order; equal scores are broken by
  detection index.
- A detection takes the unmatched non-crowd GT box with the highest IoU ≥ τ → **tp**.
- Otherwise, IoU ≥ τ with an already-matched GT box → **duplicate**. It is
  labelled 0 by default, or excluded with `duplicate_policy: exclude`.
- Otherwise, covering a crowd region (IoA ≥ τ) → **ignored_crowd**, always
  excluded.
- Otherwise → **fp**, labelled 0.

### 5.2 Filtering and caps
- `min_score` and the per-(prompt set, image, category) cap
  `max_dets_per_image_category` are applied before matching, identically for
  every prompt set.
- One category's detections can never displace another category's
  (`tests/test_caps.py`).
- `null` disables the cap. This is the **recommended setting for calibration**
  analyses, because a cap changes the population being calibrated.
- Counts are recorded in two places:
  - `run_manifest.json → filtering.evaluation_time`: totals and per prompt set;
  - `filtering.inference_time_meta`: the detector's own threshold, cap and box
    bookkeeping.

### 5.3 Detection-level calibration vs. recall/AP
- Calibration metrics use **scored detections only**. Missed objects never
  enter them.
- Recall, missed-GT counts and single-IoU 101-point mAP are reported separately
  in `detection_metrics.csv`.
- In contrast mode, `category_scope = target` rows cover the target category.
- `non_target_spillover_check` rows report the *other* categories under both
  prompt sets. A difference there means changing one query affected other
  categories, for example through the detector's per-box arg-max over queries.

### 5.4 Calibrators
- **Platt (primary):** `p = sigmoid(a·logit(s) + b)`, maximum likelihood with
  Platt's smoothed targets.
  - L-BFGS-B with the bound `a ≥ platt_min_slope` (default 1e-3) makes the
    mapping strictly increasing.
  - **It therefore preserves the score ordering and AP**, with one exception:
    scores within 1e-12 of 0 or 1 share a clipped logit and tie (tested).
  - When the unconstrained optimum would have `a ≤ min_slope` (scores
    negatively associated with correctness), the fit stops at the bound,
    `at_lower_bound = true` is written to `calibrator_params.json`, and the
    calibrated scores are nearly constant. **Report such fits**: they mean the
    source prompt's scores carry no usable ranking signal.
- **Isotonic (secondary):** monotone non-decreasing step function. It creates
  ties, so it **can change AP**.
- **Insufficient data:** a fit needs at least `min_positives` positives and
  `min_negatives` negatives.
  - With `on_insufficient: skip`, the case is marked
    `skipped_insufficient_data`, gets NaN values and is listed in
    `skipped.json`.
  - With `error`, the run aborts.
  - In contrast mode, a contrast whose target category has fewer test
    detections than `n_bins` is skipped and recorded, or raises, under the
    same setting.
  - There is never a silent fallback.

### 5.5 Metrics
- `brier`: mean (p − y)².
- `adaptive_ece`: equal-mass bins, Σ (n_b/N)·|mean p − mean y|.
- `ece_equal_width`: reported for reference only.
- `nll`: binary cross-entropy.

**Adaptive ECE is not LaECE** (Kuzucu et al., 2024) or any other
localisation-aware or IoU-weighted variant.

### 5.6 Conditions (`ovd_calib/transfer.py`)
Each target prompt set *t* is evaluated on its test images under:
- `uncalibrated`;
- `oracle`: fitted on *t*'s calibration images;
- `cross`: fitted on the other prompt set's calibration images;
- `pooled_others`: only in prompt-set mode with ≥ 3 prompt sets.

Transfer gap = `metric(cross) − metric(oracle)`, a paired difference computed
within each bootstrap replicate. In contrast mode both directions are reported
(canonical→alternate and alternate→canonical). Only the target category is
used, so `granularity` has no effect there.

### 5.7 Leakage control
- There is one seeded image-level split, shared by all prompt sets and all
  contrasts. A calibrator never sees a test image under any prompt.
- `assert_disjoint` raises `LeakageError` on overlap.
- Tests check that altering every test-image detection leaves the fitted
  calibrators unchanged.

### 5.8 Bootstrap
- Each replicate resamples **images** with replacement, using the same draw for
  every condition and prompt set (paired).
- With `resample_calibration: true`, it also resamples calibration images and
  **refits** every calibrator.
- Intervals are percentile intervals. `n_valid` counts the replicates that
  produced a value.
- Each contrast gets its own RNG stream, derived from the seed and the contrast
  id, so results do not depend on the order of contrasts.

### 5.9 Reproducibility
- Every RNG is explicit and seeded.
- `run_manifest.json` records the config, the SHA-256 of each input (including
  the contrast manifest), filtering, library versions and the contrasts used or
  excluded.
- Re-running gives byte-identical result files (tested).
- Inference samples images with `sample_image_ids(ids, n, seed)`: uniform,
  without replacement, independent of input order, and sorted before inference.

## 6. Outputs
| file | content |
|---|---|
| `summary.md` | per-contrast tables (adaptive ECE, Brier, gaps), detection quality and spill-over, skipped items |
| `calibration_metrics.csv` | contrast_id, target_category_id, relation, target, condition, method, analysis_role, source, metric, point, CI, SE, n_valid, status |
| `transfer_gaps.csv` | paired gaps vs. oracle and vs. uncalibrated |
| `detection_metrics.csv` | mAP@IoU, recall, missed GT; `category_scope` = target / non_target_spillover_check / all |
| `calibration_population.csv` | detections, positives and negatives per prompt set and split |
| `calibrator_params.json` | Platt `a`, `b`, `min_slope`, `at_lower_bound`, `converged`; isotonic breakpoint count |
| `run_manifest.json`, `match_summary.json`, `split.json`, `skipped.json`, `matched_detections.csv` | audit trail |

## 7. Tests

| file | scope |
|---|---|
| `test_io.py`, `test_matching.py`, `test_metrics.py`, `test_splits_bootstrap.py` | validation, matching, metrics, splits, bootstrap |
| `test_calibrators.py` | Platt: positive and negative association, lower bound, separation, extreme confidences, strict monotonicity, AP preservation; isotonic |
| `test_caps.py` | per-image-per-category caps; one category cannot suppress another; caps disabled; same policy for every prompt set |
| `test_contrasts.py` | rejects multi-category contrasts, template mismatches, invalid relations; contrast-mode pipeline |
| `test_sampling.py` | seeded sampling: determinism, size, invalid sizes |
| `test_inference_mocked.py` | **MOCKED** original mode (`max_class_postprocess`), regression: `target_sizes == (h, w)` for landscape, portrait, square and wide images; output pixel coordinates; query-label → category mapping; per-category caps; prompt-set consistency; empty outputs; invalid paths; padding guard |
| `test_independent.py` | **MOCKED** `independent_class_queries`: no max over classes; invariance (changing class A leaves class B bit-identical, core function and through `run_inference`); same query box across classes; class-index → category-id mapping; determinism; non-finite and invalid boxes; landscape / portrait / square / wide scaling; empty and low-confidence outputs; strict threshold; per-category caps; chunking equals unchunked; guard against an HF-emulation (numpy), not real HF code |
| `test_independent_matching_provenance.py` | candidate of class A cannot consume GT of class B; empty-GT fast path equals general path; provenance rejections; synthetic independent end-to-end run |
| `test_real_model_checks_mocked.py` | **MOCKED** tests of the comparison helper used by the real-model test: fails on query-index, score-only and each box-coordinate-only difference; passes within tolerance. Validates the checker only |
| `test_inference_real.py` | **OPT-IN real OWLv2** (3 tests: guard run on non-square images; non-target class invariance of query indices, scores and x1,y1,x2,y2, with non-vacuity from differing target token ids, non-empty non-target detections and a successful comparison; a descriptive raw-logit report for the target class, with no sensitivity threshold). Skipped unless `OVD_RUN_REAL_MODEL=1` and torch/transformers/pillow are installed. Not executed in the development sandbox. On the maintainer's GPU (v0.4.1) the guard test passed and the non-target invariance assertions passed, but the v0.4.1 target-sensitivity control failed; that control was removed in v0.4.2 and **the revised tests have not been re-run, so the complete real-model test is not claimed to pass** |
| `test_transfer_pipeline.py` | transfer conditions, leakage, insufficient data, determinism, config validation, CLI |

## 8. Verification performed in development
See `test_results.txt` for the full log of the run from a clean extracted copy
of the ZIP (counts of passed / failed / skipped are at its end and in
`CHANGELOG.md`).
- Synthetic runs completed for three configs. Outputs are in
  `results/synthetic/` (direct generator, contrasts), `results/synthetic_prompt_sets/`
  (exploratory) and `results/synthetic_independent/` (**end to end through the real
  `independent_class_queries` code path, with a MOCK model emitting raw logits and
  boxes**; not OWLv2).
- **Not executed:** real OWLv2 inference and the two opt-in real-model tests.

**Synthetic results are not evidence.** The generators *plant* the effects
(for example `alt_car` has a different score distortion than `base`) and give
non-target categories exactly identical scores. The numbers only show that the
pipeline recovers planted effects. They say nothing about calibration
transfer in real detectors, statistical significance, novelty, or publication
readiness.

## 9. Assumptions and limitations
1. **Binary labels at one IoU threshold.** Results depend on τ and on
   `duplicate_policy`.
2. **Different populations.** The canonical and alternate prompts yield
   different detection counts and TP base rates, so a gap combines score
   distortion with population shift. `calibration_population.csv` reports the
   populations.
3. **ECE estimators are biased and bin-dependent.** Percentile CIs can be
   asymmetric. Prefer paired gaps and report Brier alongside.
4. **Single split** (calibration-set variance enters only through the bootstrap
   refits).
5. **No multiple-comparison correction.**
6. **AP is single-IoU**, not pycocotools AP@[.5:.95].
7. **Small per-category samples.** Contrasts calibrate on one category, so
   sample sizes are much smaller than pooled calibration. Expect wide CIs and
   skipped contrasts on rare categories.
8. **Synonymy is a human judgement.** The `relation` and `justification` fields
   document it; they do not verify it.
9. **OWLv2 semantics.**
   - In `max_class_postprocess` mode each box keeps its arg-max class, so
     changing one prompt can move boxes between categories (the confound that
     motivated the new mode).
   - `independent_class_queries` removes that confound at the post-processing
     level, but model-level independence is an architectural assumption: each
     text is embedded separately and the logit of class c uses only text c.
     Floating-point nondeterminism (GPU kernels, batching) can still cause
     tiny differences, checked only by the opt-in real-model test.
   - Class-conditional proposal scores are not the detector's standard output
     and are not comparable with COCO or published OWLv2 results.
   - The real-model path and the padding guard against real transformers are
     not exercised by the automated suite.
10. **No NMS.** Overlapping proposals count as duplicates; see the
    duplicate-policy discussion above.
11. **History.** v0.2 was rebuilt from scratch because the original archive was
    unavailable; v0.3 and v0.4 apply independent reviews (`CHANGELOG.md`).
