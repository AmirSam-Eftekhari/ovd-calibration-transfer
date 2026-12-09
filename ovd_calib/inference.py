"""OWLv2 inference -> detections file (optional component).

TWO INFERENCE MODES (explicit, recorded in ``meta.inference_mode``; never mixed
within one detections file)
---------------------------------------------------------------------------
* ``independent_class_queries`` (recommended for the lexical calibration-transfer
  experiment): every (image query, class) pair is its own candidate with
  ``score = sigmoid(logit[q, c])`` and the query's box. No max over classes, so
  changing the prompt of class A cannot change scores/boxes of class B. See
  :mod:`ovd_calib.independent`. This is class-conditional PROPOSAL scoring, not
  standard OWLv2 post-processed detection.
* ``max_class_postprocess`` (original/backward-comparison mode): Hugging Face
  ``post_process_object_detection``, which keeps only each box's highest-scoring
  class. Cross-class competition makes class B's detections depend on class A's
  prompt, which confounds a lexical-contrast experiment.

STATUS OF TESTS
---------------
* The inference *logic* of both modes is unit-tested with MOCKED processor/model
  objects (``tests/test_inference_mocked.py``, ``tests/test_independent.py``);
  no model is downloaded.
* Real OWLv2 execution (``run_owlv2``) is NOT exercised by the automated suite in
  the development sandbox (no PyTorch/GPU/network there). It is covered only by
  the opt-in ``tests/test_inference_real.py`` (``OVD_RUN_REAL_MODEL=1``). This
  repository contains no evidence of a real-model run unless a real run's
  detections file / manifest is added to it.

BOX COORDINATES
---------------
OWLv2 pads every image to a square (bottom/right) before inference, so raw
``pred_boxes`` are normalised to the padded square. Pixel boxes are obtained by
scaling with ``max(height, width)``. In ``max_class_postprocess`` mode we pass the
ORIGINAL ``(height, width)`` as ``target_sizes`` and rely on HF doing that
scaling; ``run_owlv2`` first calls :func:`verify_padding_aware_postprocess` and
aborts if the installed post-processing is not padding-aware. In
``independent_class_queries`` mode we apply the same convention ourselves
(:func:`ovd_calib.independent.scale_boxes_padded`) and ``run_owlv2`` also
checks it against HF post-processing on constructed single-class tensors (not real-model outputs). Boxes are NOT clipped: a box extending
past the image border is kept unchanged and counted; a box lying entirely
outside the image (in the padding) or with non-positive width/height is dropped
and counted. All counts are written to ``meta.filter_stats``.

CLASS ORDER
-----------
All category prompts of one prompt set are queried together in ascending
category-id order, identical for every prompt set; label/column ``k`` maps to the
k-th category id. ``score_threshold`` (strict ``>``, like HF) and the
per-image-per-category cap ``top_k_per_category`` (``None`` = no cap) are
identical for all prompt sets.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .contrasts import parse_contrasts
from .errors import ConfigError, ValidationError
from .independent import (INDEP_FILTER_KEYS, candidates_to_detections, independent_class_candidates,
                          scale_boxes_padded, to_numpy)
from .io import load_ground_truth, load_json, load_prompt_sets, sha256_file
from .sampling import sample_image_ids
from .sqlite_store import SQLiteDetectionStore

MODE_INDEPENDENT = "independent_class_queries"
MODE_MAX_CLASS = "max_class_postprocess"
INFERENCE_MODES = (MODE_INDEPENDENT, MODE_MAX_CLASS)
MODE_DESCRIPTIONS = {
    MODE_INDEPENDENT: "class-conditional proposal scoring: score=sigmoid(logit[query,class]) for every class "
                      "independently, query box shared across classes, no max over classes, no NMS; NOT "
                      "standard OWLv2 post-processed detection",
    MODE_MAX_CLASS: "Hugging Face post_process_object_detection: each box assigned to its highest-scoring "
                    "class (cross-class competition)",
}

FILTER_KEYS = ("n_raw_boxes", "n_dropped_degenerate", "n_dropped_outside_image",
               "n_kept_partially_outside", "n_truncated_by_cap", "n_written")


def _to_list(x: Any) -> list:
    """Tensor / ndarray / list -> plain Python list (no torch import needed)."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "tolist"):
        return x.tolist()
    return list(x)


def _post_process_fn(processor) -> Callable:
    ip = getattr(processor, "image_processor", None)
    fn = getattr(ip, "post_process_object_detection", None)
    if fn is None:
        raise RuntimeError("processor.image_processor.post_process_object_detection not found; "
                           "unsupported transformers version")
    return fn


# --------------------------------------------------------------------------- #
# Padding-awareness guard
# --------------------------------------------------------------------------- #
# (height, width), normalised cx, cy, w, h relative to the padded square,
# expected xyxy pixel box in ORIGINAL image coordinates.
_GUARD_CASES = [
    ((100, 200), (0.5, 0.25, 0.5, 0.5), (50.0, 0.0, 150.0, 100.0)),   # landscape
    ((200, 100), (0.25, 0.5, 0.5, 0.5), (0.0, 50.0, 100.0, 150.0)),   # portrait
    ((150, 150), (0.5, 0.5, 0.2, 0.4), (60.0, 45.0, 90.0, 105.0)),    # square
]


def verify_padding_aware_postprocess(post_process: Callable, make_outputs: Callable, tol: float = 1e-3) -> None:
    """Abort unless ``post_process(outputs, target_sizes=[(h, w)])`` maps boxes
    normalised to the padded square onto original-image pixels.

    ``make_outputs(logits, pred_boxes)`` builds a model-output-like object from
    nested lists of shape (1, n_boxes, n_queries) and (1, n_boxes, 4).
    """
    for (h, w), cxcywh, expected in _GUARD_CASES:
        outputs = make_outputs([[[10.0]]], [[list(cxcywh)]])
        res = post_process(outputs=outputs, threshold=0.0, target_sizes=[(h, w)])[0]
        boxes = _to_list(res["boxes"])
        if len(boxes) != 1 or any(abs(a - b) > tol for a, b in zip(boxes[0], expected)):
            raise RuntimeError(
                "Installed OWLv2 post-processing is not padding-aware for target_sizes=(height, width): "
                f"for image (h={h}, w={w}) expected box {expected}, got {boxes}. "
                "Upgrade transformers (see requirements-inference.txt)."
            )


# --------------------------------------------------------------------------- #
# Per-image conversion
# --------------------------------------------------------------------------- #
def convert_results(
    result: Mapping[str, Any],
    categories: Sequence[int],
    image_size: Tuple[int, int],
    top_k_per_category: Optional[int],
) -> Tuple[List[Dict], Dict[str, int]]:
    """HF post-processed result (xyxy pixels) -> list of {category_id, bbox[xywh], score}."""
    w_img, h_img = image_size
    scores = [float(s) for s in _to_list(result["scores"])]
    labels = [int(l) for l in _to_list(result["labels"])]
    boxes = [list(map(float, b)) for b in _to_list(result["boxes"])]
    if not (len(scores) == len(labels) == len(boxes)):
        raise RuntimeError(f"post-processing returned mismatched lengths: "
                           f"{len(scores)} scores, {len(labels)} labels, {len(boxes)} boxes")
    stats = dict.fromkeys(FILTER_KEYS, 0)
    stats["n_raw_boxes"] = len(scores)
    by_cat: Dict[int, List[Tuple[float, int, List[float]]]] = {}
    for idx, (s, lab, (x1, y1, x2, y2)) in enumerate(zip(scores, labels, boxes)):
        if not (0 <= lab < len(categories)):
            raise RuntimeError(f"query label {lab} out of range for {len(categories)} category prompts")
        if not all(math.isfinite(v) for v in (s, x1, y1, x2, y2)):
            raise RuntimeError(f"non-finite score/box from post-processing: {s}, {(x1, y1, x2, y2)}")
        if x2 <= x1 or y2 <= y1:
            stats["n_dropped_degenerate"] += 1
            continue
        if x1 >= w_img or y1 >= h_img or x2 <= 0 or y2 <= 0:
            stats["n_dropped_outside_image"] += 1
            continue
        if x1 < 0 or y1 < 0 or x2 > w_img or y2 > h_img:
            stats["n_kept_partially_outside"] += 1
        by_cat.setdefault(categories[lab], []).append((s, idx, [x1, y1, x2 - x1, y2 - y1]))
    out = []
    for cat in sorted(by_cat):
        ranked = sorted(by_cat[cat], key=lambda t: (-t[0], t[1]))
        if top_k_per_category is not None:
            stats["n_truncated_by_cap"] += max(0, len(ranked) - top_k_per_category)
            ranked = ranked[:top_k_per_category]
        out += [{"category_id": cat, "bbox": b, "score": s} for s, _, b in ranked]
    stats["n_written"] = len(out)
    return out, stats


# --------------------------------------------------------------------------- #
# Independent-mode scaling check against the HF reference
# --------------------------------------------------------------------------- #
def verify_independent_matches_reference(post_process: Callable, make_outputs: Callable, tol: float = 1e-3) -> None:
    """With ONE class, max over classes is the identity, so our independent boxes/scores
    must equal HF post-processing. Aborts otherwise (guards our scaling convention)."""
    import numpy as np

    for (h, w), cxcywh, _expected in _GUARD_CASES:
        outputs = make_outputs([[[1.5]]], [[list(cxcywh)]])
        ref = post_process(outputs=outputs, threshold=0.0, target_sizes=[(h, w)])[0]
        cands, _ = independent_class_candidates(outputs.logits, outputs.pred_boxes, (w, h), 0.0)
        rb = to_numpy(ref["boxes"]).reshape(-1, 4)
        rs = to_numpy(ref["scores"]).reshape(-1)
        if len(cands) != len(rs) or not np.allclose(cands.xyxy, rb, atol=tol) or not np.allclose(cands.score, rs, atol=1e-5):
            raise RuntimeError(
                "independent_class_queries box/score conversion disagrees with HF post-processing for "
                f"image (h={h}, w={w}): ours {cands.xyxy.tolist()} / {cands.score.tolist()}, "
                f"HF {rb.tolist()} / {rs.tolist()}"
            )


# --------------------------------------------------------------------------- #
# Driver (model-agnostic; mocks can be injected)
# --------------------------------------------------------------------------- #
def _check_contrast_coverage(contrasts, use: List[str]) -> None:
    referenced = {c.canonical_prompt_set for c in contrasts} | {c.alternate_prompt_set for c in contrasts}
    missing = sorted(referenced - set(use))
    extra = sorted(set(use) - referenced)
    if missing or extra:
        raise ValidationError(
            f"prompt sets to run do not match the contrast manifest: contrasts reference {sorted(referenced)}; "
            f"missing from the run: {missing}; run but not referenced by any contrast: {extra}"
        )


def run_inference(
    ground_truth: str,
    prompts: str,
    image_dir: str,
    out_path: str,
    processor: Any,
    model: Any,
    *,
    inference_mode: str,
    prompt_ids: Optional[List[str]] = None,
    score_threshold: float = 0.01,
    top_k_per_category: Optional[int] = 100,
    class_chunk_size: Optional[int] = None,
    max_images: Optional[int] = None,
    seed: int = 0,
    device: str = "cpu",
    contrasts: Optional[str] = None,
    require_image_files: bool = True,
    image_loader: Optional[Callable[[Path], Any]] = None,
    inference_context: Callable[[], Any] = contextlib.nullcontext,
    model_name: str = "unknown",
    extra_meta: Optional[Dict] = None,
) -> Path:
    if inference_mode not in INFERENCE_MODES:
        raise ConfigError(f"inference_mode must be one of {list(INFERENCE_MODES)} (no default, to avoid "
                          f"silently mixing modes), got {inference_mode!r}")
    if not (isinstance(score_threshold, (int, float)) and 0.0 <= score_threshold <= 1.0):
        raise ConfigError(f"score_threshold must be in [0, 1], got {score_threshold!r}")
    if top_k_per_category is not None and (isinstance(top_k_per_category, bool)
                                           or not isinstance(top_k_per_category, int) or top_k_per_category < 1):
        raise ConfigError(f"top_k_per_category must be a positive integer or None, got {top_k_per_category!r}")
    if class_chunk_size is not None and (isinstance(class_chunk_size, bool)
                                         or not isinstance(class_chunk_size, int) or class_chunk_size < 1):
        raise ConfigError(f"class_chunk_size must be a positive integer or None, got {class_chunk_size!r}")

    gt = load_ground_truth(ground_truth)
    psets = load_prompt_sets(prompts, gt.categories)
    use = list(prompt_ids) if prompt_ids else list(psets)
    unknown = [p for p in use if p not in psets]
    if unknown:
        raise ValidationError(f"unknown prompt set(s) {unknown}; defined: {list(psets)}")
    if len(set(use)) != len(use):
        raise ValidationError(f"duplicate prompt set ids requested: {use}")
    contrast_meta = None
    if contrasts is not None:
        cs = parse_contrasts(load_json(contrasts), psets, gt.categories, source=str(contrasts))
        _check_contrast_coverage(cs, use)
        contrast_meta = {"path": str(contrasts), "sha256": sha256_file(contrasts),
                         "contrast_ids": [c.contrast_id for c in cs]}
    raw_gt = load_json(ground_truth)
    file_names: Dict[int, Optional[str]] = {im["id"]: im.get("file_name") for im in raw_gt["images"]}
    image_ids = sample_image_ids(gt.image_ids, max_images, seed)

    image_dir_p = Path(image_dir)
    if require_image_files:
        # Fail fast on every missing file before running any model call.
        if not image_dir_p.is_dir():
            raise ValidationError(f"image directory not found: {image_dir_p}")
        no_name = [i for i in image_ids if not file_names.get(i)]
        missing = [str(image_dir_p / file_names[i]) for i in image_ids
                   if file_names.get(i) and not (image_dir_p / file_names[i]).is_file()]
        if no_name or missing:
            raise ValidationError(
                f"{len(no_name)} sampled image(s) without file_name (e.g. {no_name[:5]}), "
                f"{len(missing)} image file(s) not found (e.g. {missing[:5]})"
            )
    if image_loader is None:
        from PIL import Image

        image_loader = lambda p: Image.open(p).convert("RGB")  # noqa: E731

    categories = sorted(gt.categories)
    post_process = _post_process_fn(processor) if inference_mode == MODE_MAX_CLASS else None
    keys = INDEP_FILTER_KEYS if inference_mode == MODE_INDEPENDENT else FILTER_KEYS
    filter_stats = {p: dict.fromkeys(keys, 0) for p in use}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sqlite_mode = out_path.suffix.lower() == ".sqlite"
    temp_path = out_path.with_name(out_path.name + ".partial")
    store = None

    def cleanup_temp_files():
        for candidate in (
            temp_path,
            Path(str(temp_path) + "-wal"),
            Path(str(temp_path) + "-shm"),
        ):
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass

    if sqlite_mode:
        cleanup_temp_files()

    try:
        if sqlite_mode:
            store = SQLiteDetectionStore(temp_path, overwrite=True)
            detections = None
        else:
            detections: List[Dict] = []

        with inference_context():
            for iid in image_ids:
                image = image_loader(image_dir_p / file_names[iid])
                w, h = image.size

                for pid in use:
                    texts = [psets[pid].category_prompts[c] for c in categories]
                    inputs = processor(text=[texts], images=image, return_tensors="pt")

                    if hasattr(inputs, "to"):
                        inputs = inputs.to(device)

                    outputs = model(**inputs)

                    if inference_mode == MODE_INDEPENDENT:
                        cands, stats = independent_class_candidates(
                            outputs.logits,
                            outputs.pred_boxes,
                            (w, h),
                            score_threshold,
                            top_k_per_category,
                            class_chunk_size,
                        )
                        dets = candidates_to_detections(cands, categories, iid, pid)

                    else:
                        result = post_process(
                            outputs=outputs,
                            threshold=score_threshold,
                            target_sizes=[(h, w)],
                        )[0]
                        raw_dets, stats = convert_results(
                            result, categories, (w, h), top_k_per_category
                        )
                        dets = [
                            {"image_id": iid, "prompt_id": pid, **d}
                            for d in raw_dets
                        ]

                    for k, v in stats.items():
                        filter_stats[pid][k] += v

                    if sqlite_mode:
                        store.add_batch(dets)
                    else:
                        detections.extend(dets)

        meta = {
            "detector": model_name,
            "synthetic": False,
            "inference_mode": inference_mode,
            "inference_mode_description": MODE_DESCRIPTIONS[inference_mode],
            "score_threshold": float(score_threshold),
            "score_threshold_rule": "keep score > threshold (strict, as in HF post-processing)",
            "cap_policy": "none" if top_k_per_category is None else "per_image_per_category",
            "top_k_per_category": top_k_per_category,
            "class_chunk_size": class_chunk_size,
            "max_images": max_images,
            "sampling_seed": seed,
            "target_size_convention": (
                "independent: own padding-aware scaling by max(height, width) (checked against HF)"
                if inference_mode == MODE_INDEPENDENT
                else "original (height, width); padding-aware HF post-processing"
            ),
            "query_order": "ascending category id, identical for every prompt set",
            "category_order": categories,
            "prompt_texts": {
                p: {str(c): psets[p].category_prompts[c] for c in categories}
                for p in use
            },
            "contrast_manifest": contrast_meta,
            "filter_stats": filter_stats,
            "image_ids": image_ids,
            "prompt_ids": use,
            **(extra_meta or {}),
        }

        if sqlite_mode:
            store.set_meta(meta)
            store.close()
            store = None
            os.replace(temp_path, out_path)
        else:
            out_path.write_text(
                json.dumps({"meta": meta, "detections": detections}) + "\n",
                encoding="utf-8",
            )

        return out_path

    except Exception:
        if store is not None:
            store.close()
            store = None

        if sqlite_mode:
            cleanup_temp_files()

        raise


def run_owlv2(
    ground_truth: str,
    prompts: str,
    image_dir: str,
    out_path: str,
    *,
    inference_mode: str,
    model_name: str = "google/owlv2-base-patch16-ensemble",
    prompt_ids: Optional[List[str]] = None,
    score_threshold: float = 0.01,
    top_k_per_category: Optional[int] = 100,
    class_chunk_size: Optional[int] = None,
    max_images: Optional[int] = None,
    device: Optional[str] = None,
    seed: int = 0,
    contrasts: Optional[str] = None,
) -> Path:
    """Real OWLv2 run (not exercised by the automated suite; see module docstring)."""
    if inference_mode not in INFERENCE_MODES:
        raise ConfigError(f"inference_mode must be one of {list(INFERENCE_MODES)}, got {inference_mode!r}")
    try:
        import platform
        import sys

        import numpy
        import torch
        import transformers
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
    except ImportError as e:  # pragma: no cover - environment dependent
        raise ImportError(
            "Inference needs the optional dependencies in requirements-inference.txt "
            "(torch, transformers, pillow)."
        ) from e

    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = Owlv2Processor.from_pretrained(model_name)
    model = Owlv2ForObjectDetection.from_pretrained(model_name).to(device).eval()

    def make_outputs(logits, pred_boxes):
        return SimpleNamespace(logits=torch.tensor(logits), pred_boxes=torch.tensor(pred_boxes))

    # Both modes verify HF's padding-aware convention; independent mode additionally
    # verifies that our own scaling reproduces it.
    hf_pp = _post_process_fn(processor)
    verify_padding_aware_postprocess(hf_pp, make_outputs)
    if inference_mode == MODE_INDEPENDENT:
        verify_independent_matches_reference(hf_pp, make_outputs)
    return run_inference(
        ground_truth, prompts, image_dir, out_path, processor, model,
        inference_mode=inference_mode, prompt_ids=prompt_ids, score_threshold=score_threshold,
        top_k_per_category=top_k_per_category, class_chunk_size=class_chunk_size, max_images=max_images,
        seed=seed, device=device, contrasts=contrasts, inference_context=torch.inference_mode,
        model_name=model_name,
        extra_meta={
            "model_name": model_name, "model_class": type(model).__name__,
            "processor_name": model_name, "processor_class": type(processor).__name__,
            "transformers_version": transformers.__version__, "torch_version": torch.__version__,
            "cuda_version": getattr(torch.version, "cuda", None), "numpy_version": numpy.__version__,
            "python_version": sys.version.split()[0], "platform": platform.platform(), "device": device,
        },
    )
