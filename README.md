# ovd-calib-transfer (v0.3.0)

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

> **Status.**
> - The evaluation pipeline is implemented and tested on synthetic data.
> - The OWLv2 inference logic is tested with **mocked** processor and model
>   objects only.
> - The real OWLv2 model has **never been run** in development: there was no
>   PyTorch, GPU or network. An opt-in test for it exists (§7).
> - No results on real detectors or real data are included or claimed.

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
pip install -r requirements-inference.txt             # OPTIONAL: torch/transformers/pillow (untested here)
```

## 2. Quick start (no GPU, no downloads)

```bash
python -m pytest -q                                              # all tests (1 opt-in test is skipped)
python -m ovd_calib validate --config configs/synthetic.yaml
python -m ovd_calib run      --config configs/synthetic.yaml                 # main: isolated contrasts
python -m ovd_calib run      --config configs/synthetic_prompt_sets.yaml     # exploratory: whole prompt sets
cat results/synthetic/summary.md
```

The synthetic data in `data/synthetic/` is deterministic. Regenerating it
gives byte-identical files:
`python -m ovd_calib make-synthetic --out data/synthetic --n-images 400 --seed 0`.

## 3. Real data (e.g. COCO val2017 + OWLv2). Do not start with the full set.

1. Put `instances_val2017.json` and the images under `data/coco/`.
2. Write `data/coco/prompts.json` with one `base` prompt set (template
   `a photo of {expression}` for all categories) and one alternate prompt set
   per contrast. Each alternate set changes one category only.
3. Write `data/coco/contrasts.json` (§4.4), then validate the setup:
   `python -m ovd_calib validate --config configs/coco_owlv2_template.yaml`.
4. Check inference on a **small seeded sample** first, and look at the boxes:
   ```bash
   python -m ovd_calib infer --ground-truth data/coco/instances_val2017.json \
       --prompts data/coco/prompts.json --image-dir data/coco/val2017 \
       --out data/coco/detections_owlv2_sample.json \
       --score-threshold 0.01 --top-k-per-category 100 --max-images 50 --seed 0
   OVD_RUN_REAL_MODEL=1 python -m pytest -v tests/test_inference_real.py
   ```
   `--no-cap` disables the per-category cap.
5. Only then run the full inference, edit the paths in
   `configs/coco_owlv2_template.yaml`, and run `python -m ovd_calib run --config ...`.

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
{"meta": {"image_ids": [...], "prompt_ids": [...], "score_threshold": 0.01,
          "cap_policy": "per_image_per_category", "top_k_per_category": 100, "filter_stats": {...}},
 "detections": [{"image_id": 1, "prompt_id": "base", "category_id": 3,
                 "bbox": [x, y, w, h], "score": 0.83}]}
```
`meta.image_ids` lists every image the detector was run on, including images
with no detections. Extra `meta` keys are copied into the run manifest.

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
| `test_inference_mocked.py` | **MOCKED** OWLv2: `target_sizes == (h, w)` for landscape, portrait, square and wide images; output pixel coordinates; query-label → category mapping; per-category caps; prompt-set consistency; empty outputs; invalid paths; padding guard |
| `test_inference_real.py` | **OPT-IN real model**; skipped unless `OVD_RUN_REAL_MODEL=1` and torch/transformers/pillow are installed |
| `test_transfer_pipeline.py` | transfer conditions, leakage, insufficient data, determinism, config validation, CLI |

## 8. Verification performed in development
See `test_results.txt` for the full log of the run from a clean extracted copy
of the ZIP.
- Synthetic runs completed for both configs. Outputs are in
  `results/synthetic/` (contrasts) and `results/synthetic_prompt_sets/`
  (exploratory).
- **Not executed:** real OWLv2 inference and the opt-in real-model test.

**Synthetic results are not evidence.** The generator *plants* the effects:
- `alt_car` has a different score distortion from `base`;
- `alt_bicycle` has the same distortion;
- non-target categories are copied exactly, which is an idealised detector with
  no cross-query interaction.

The synthetic numbers only show that the pipeline recovers planted effects.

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
9. **OWLv2 detector semantics.** Each box keeps its arg-max query, so changing
   one query can move boxes between categories (see the spill-over rows). The
   real-model path, and the padding guard against real transformers, are
   untested.
10. **The v0.2 audit history is not repeated here.** v0.2 was rebuilt from
    scratch because the original archive was unavailable. v0.3 applies the
    independent review in the table at the top.
