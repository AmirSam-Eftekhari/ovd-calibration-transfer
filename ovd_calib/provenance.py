"""Run-provenance checks on the detections ``meta`` block.

Purpose: never silently mix inference modes, and make sure every prompt set was
produced with identical images, class order and thresholds, and with the prompt
texts that ``prompts.json`` now contains.

Allowed ``meta.inference_mode`` values:
  independent_class_queries  class-conditional proposal scoring (see independent.py)
  max_class_postprocess      Hugging Face post-processing (max over classes)
  synthetic_generator        direct synthetic generator; requires meta.synthetic = true
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from .errors import ValidationError
from .inference import INDEP_FILTER_KEYS, FILTER_KEYS, MODE_INDEPENDENT, MODE_MAX_CLASS
from .io import GroundTruth, PromptSet

MODE_SYNTHETIC = "synthetic_generator"
KNOWN_MODES = (MODE_INDEPENDENT, MODE_MAX_CLASS, MODE_SYNTHETIC)
REAL_REQUIRED = ("model_name", "processor_name", "transformers_version", "torch_version",
                 "sampling_seed", "score_threshold", "cap_policy")


def check_provenance(
    meta: Mapping[str, Any],
    gt: GroundTruth,
    prompt_sets: Mapping[str, PromptSet],
    prompt_ids: list,
    expected_mode: Optional[str] = None,
) -> None:
    errs = []
    mode = meta.get("inference_mode")
    if mode not in KNOWN_MODES:
        raise ValidationError(
            f"detections meta.inference_mode must be one of {list(KNOWN_MODES)}, got {mode!r}. "
            "Regenerate the detections with an explicit --inference-mode; files without it cannot be "
            "attributed to a mode and are refused so old and new outputs are never mixed silently."
        )
    if expected_mode is not None and mode != expected_mode:
        errs.append(f"detections were produced in mode {mode!r} but experiment.inference_mode requires "
                    f"{expected_mode!r}")
    if mode == MODE_SYNTHETIC and meta.get("synthetic") is not True:
        errs.append("inference_mode 'synthetic_generator' requires meta.synthetic = true")
    if mode != MODE_SYNTHETIC and meta.get("synthetic") is not True:
        missing = [k for k in REAL_REQUIRED if meta.get(k) in (None, "")]
        if missing:
            errs.append(f"meta is missing provenance field(s) {missing} (model/processor/library versions, "
                        "seed, threshold, cap policy must be recorded)")
    if meta.get("category_order") != sorted(gt.categories):
        errs.append(f"meta.category_order {meta.get('category_order')!r} != sorted ground-truth category ids "
                    f"{sorted(gt.categories)}; all prompt sets must use the same class order")
    texts = meta.get("prompt_texts")
    if not isinstance(texts, Mapping):
        errs.append("meta.prompt_texts missing (prompt texts used at inference must be recorded)")
    else:
        for pid in prompt_ids:
            have = texts.get(pid)
            want = {str(c): t for c, t in prompt_sets[pid].category_prompts.items()}
            if have != want:
                diff = sorted(k for k in set(want) | set(have or {}) if (have or {}).get(k) != want.get(k))
                errs.append(f"prompt set {pid!r}: prompts used at inference differ from the prompts file for "
                            f"category id(s) {diff}")
    fs = meta.get("filter_stats")
    if mode in (MODE_INDEPENDENT, MODE_MAX_CLASS):
        want_keys = set(INDEP_FILTER_KEYS if mode == MODE_INDEPENDENT else FILTER_KEYS)
        if not isinstance(fs, Mapping):
            errs.append("meta.filter_stats missing")
        else:
            for pid in prompt_ids:
                if not isinstance(fs.get(pid), Mapping) or set(fs[pid]) != want_keys:
                    errs.append(f"meta.filter_stats[{pid!r}] does not have the key set of mode {mode!r}; the "
                                "file may combine outputs of different inference modes")
    if errs:
        raise ValidationError("provenance check failed:\n  - " + "\n  - ".join(errs))
