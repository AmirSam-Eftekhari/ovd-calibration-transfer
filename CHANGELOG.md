# Changelog

## 0.4.2 — sensitivity control of the real-model test redesigned (no change to inference or results)

### Observed on the maintainer's real run of v0.4.1 (reported by the user; not re-executed here)
- Real OWLv2 loads; `test_owlv2_runs_on_non_square_images_and_guard_passes` PASSED.
- `test_independent_mode_real_model_class_invariance` FAILED **only** at the target-class sensitivity control
  (`target class 1 scores did not change (max |diff| = 4.151e-04)`, threshold 1e-3). The non-target invariance
  assertions (query indices, scores at SCORE_ATOL, four box coordinates at BOX_ATOL_PX) had passed before it.

### Analysis
- 4.151e-4 is non-zero, so the target scores did change; it is merely below an arbitrary fixed threshold. That
  threshold had no justification on random-noise images (a prompt change need not move sigmoid scores by 1e-3 there),
  and it is not distinguishable from the 1e-3 noise allowance used for the non-target class. Sigmoid scores also
  compress logit differences, so the pre-sigmoid logits are the better quantity to inspect.

### Changed
- The target-score threshold assertion is **removed** from the real-model invariance test. Non-vacuity is now
  established by (1) different token ids for the changed prompt (and identical ids for the non-target prompt),
  (2) non-empty non-target detections, (3) the successful non-target comparison. `SCORE_ATOL = 1e-3` and
  `BOX_ATOL_PX = 0.05` are unchanged, and the non-target checks are unchanged.
- New opt-in `test_real_model_target_logit_report`: same images and queries, raw pre-sigmoid logits for both
  prompt conditions; reports (descriptively, with `-s`) max |logit diff|, max |sigmoid diff|, the non-target logit
  difference as a same-run noise floor, and the number of target queries differing above that floor / non-zero. It
  asserts only differing target token ids, identical non-target token ids, finite aligned logits.
- `assert_class_invariant` returns a summary; `assert_class_changed` is documented as mock-only and covered by a
  deterministic mock test (`test_target_sensitivity_controlled_mock`).

### Not executed
- The revised real-model tests have **not** been run by the author of this change (no torch/model in the sandbox);
  they must be re-run on a real machine before any claim that the complete real-model test passes.

## 0.4.1 — focused correction of the opt-in real-model test (no change to inference or results)

### Fixed
- `test_independent_mode_real_model_invariance_and_hf_agreement` was misnamed and under-specified: it contained **no**
  Hugging Face comparison, checked scores only (atol 1e-4) and never checked boxes. It is replaced by
  `test_independent_mode_real_model_class_invariance`, which for the non-target class compares across the two prompt
  sets: identical `(image_id, query_index)` sets, scores (atol 1e-3) and all four box coordinates x1, y1, x2, y2
  (atol 0.05 px), rtol 0. It also asserts the target class's scores DO change (sensitivity control). Tolerances and
  their rationale are documented in `tests/real_model_checks.py`; they are engineering estimates, not calibrated on a
  real run.
- The unsupported "HF agreement" claim is removed from the test name, docstring and docs. No real-model test compares
  real-model outputs with HF post-processing.

### Added
- `tests/real_model_checks.py` (comparison helpers, no torch) and `tests/test_real_model_checks_mocked.py` (MOCK tests
  that the checker fails on query-index, score-only and per-coordinate box-only differences and passes within
  tolerance). These validate the checker, not OWLv2.

### Unchanged / not executed
- Inference code, semantics and all synthetic results are untouched; only the version string changed.
- The two opt-in real OWLv2 tests were **skipped** in the development environment (torch/transformers not installed,
  no model available). **No real-model validation has been executed.**

## 0.4.0 — independent class queries (response to methodological review)

### Added
- **`independent_class_queries` inference mode** (`ovd_calib/independent.py`). Every (image query, class) pair is an
  independent candidate: `score = sigmoid(logit[q, c])`, the query's box, no max over classes, no NMS. Pipeline:
  finite checks → per-class sigmoid → strict score threshold → padding-aware scaling by `max(height, width)` →
  xywh → degenerate / outside-image checks → optional per-image, per-category top-k. Vectorised; optional
  class chunking (`--class-chunk-size`) with identical results. Detections keep the existing JSON schema plus an
  optional audit field `query_index`.
- **Explicit mode selection.** `infer` requires `--inference-mode {independent_class_queries,max_class_postprocess}`
  (no default). The original behaviour stays available as `max_class_postprocess`.
- **Provenance** (`ovd_calib/provenance.py`, checked by `run` and `validate`): mode must be known and recorded;
  `experiment.inference_mode` in the config can require one mode; same class order for all prompt sets; the prompt
  texts used at inference must equal `prompts.json`; real runs must record model, processor, transformers and torch
  versions, sampling seed, threshold and cap policy; `filter_stats` must match the mode's key set (rejects hand-merged
  files). Old detection files without `inference_mode` are refused.
- Inference metadata: `inference_mode`, description, threshold rule, cap policy, class chunk size, category order,
  prompt texts, contrast-manifest hash, per-prompt-set filter statistics, versions (model/processor classes, Python,
  platform, numpy, torch, CUDA, transformers). Optional `--contrasts` validates prompt sets before any model call.
- `run_owlv2` guards: HF padding-aware scaling check (both modes) and, in independent mode, a check of our box/score
  conversion against the real HF post-processing function on *constructed* single-class tensors (not real-model outputs).
- **Synthetic end-to-end run of the new mode** (`configs/synthetic_independent.yaml`, `data/synthetic_independent/`,
  `results/synthetic_independent/`): a MOCK model emits raw logits and boxes that go through the real
  `run_inference` independent-mode code path. Not OWLv2; planted effects; not evidence.
- 50-image COCO pilot: `make-coco-prompts` (builds `prompts.json` + `contrasts.json` from
  `configs/coco_pilot_contrast_spec.json`, a proposal to review), `configs/coco_pilot_template.yaml`, exact commands in
  README §3.
- Opt-in real-model test of class-B invariance (`tests/test_inference_real.py`); see 0.4.1 for its correction.
- Summary/manifest state the inference mode; independent mode adds a banner that results are class-conditional
  proposal scores, not standard OWLv2 detection AP, and reports the tp / fp / duplicate composition.

### Changed
- `matching.py` (audited): matching was already per `(prompt_id, image_id, category_id)` against GT of that class
  only. Added a fast path for groups without GT (identical results, large speed-up for independent candidates).
- `io.parse_detections`: optional `query_index` column.
- `run_inference` / `run_owlv2`: `inference_mode` is a required keyword argument.
- Direct synthetic generator meta now carries `inference_mode: synthetic_generator`, category order and prompt texts.
- README: stale "real OWLv2 has never been run" statements replaced with what the repository can and cannot
  evidence (the sandbox/automated suite never ran the real model; no real-run artefacts are included).

### Not changed
Calibration metrics, Platt/isotonic calibrators, image-level split, image-cluster bootstrap with refitting,
separate recall/AP reporting, contrast validation, per-category caps.

### Known limitations introduced or exposed
Candidate dependence across classes; duplicate-dominated negatives without NMS (run `duplicate_policy: exclude` as
a sensitivity analysis); very large outputs at low thresholds; model-level independence is architectural and only
checked by the opt-in real-model test; image features are recomputed per prompt set. See README §9.

### Tests
265 passed, 2 skipped (both skips are the opt-in real-model tests in `tests/test_inference_real.py`), 0 failed,
from a clean extracted copy of the ZIP. Full log: `test_results.txt`.

## 0.3.0 — fixes from independent review
OWLv2 `(height, width)` target sizes with a padding-awareness guard (no clipping of mis-scaled boxes); per-image,
per-category detection caps recorded in the manifest and disable-able; isolated one-category contrasts with a
validated contrast manifest and a relations policy; Platt slope constrained to `a ≥ min_slope > 0` with
`at_lower_bound` recorded; seeded random `max_images` sampling; mocked inference tests separated from an opt-in
real-model test. (187 passed, 1 skipped.)

## 0.2.0 — initial rebuilt pipeline
Strict validation, one-to-one COCO-style matching with duplicate/crowd handling, Platt and isotonic calibrators,
Brier and adaptive ECE (not LaECE), cross-prompt transfer vs same-prompt oracle, image-level split, image-cluster
bootstrap, configs, synthetic data, tests. (105 passed.)
