"""Deterministic synthetic dataset for smoke-testing the pipeline (no GPU, no COCO).

The generator mimics the *structure* of OVD outputs, not any real detector.

Prompt sets follow the isolated-contrast design: ``base`` uses the template
"a photo of {expression}" for every category; each ``alt_*`` set changes the
prompt of exactly ONE category and keeps all other prompts identical.

* Each GT object has a latent difficulty shared across prompt sets.
* Non-target categories of an ``alt_*`` set get *exactly* the same detections
  as ``base`` (an idealised detector without cross-query interaction).
* The target category is re-generated with its own recall, false-positive
  rate and score distortion ``score = sigmoid(temperature * z + bias)``.
  ``alt_car`` uses a different distortion than ``base`` (planted transfer
  failure); ``alt_bicycle`` uses the same distortion (planted successful
  transfer, up to sampling noise); ``alt_dog`` is a hyponym contrast
  ("puppy") that the default config excludes from the main analysis.
* Poorly localised boxes, duplicates and crowd regions are injected so every
  matching branch is exercised.

Nothing produced here is an experimental result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

CATEGORIES = [(1, "dog"), (2, "cat"), (3, "car"), (4, "bicycle")]
TEMPLATE = "a photo of {expression}"
BASE_EXPRESSIONS = {1: "a dog", 2: "a cat", 3: "a car", 4: "a bicycle"}

# (prompt set id, target category, alternate expression, relation, justification)
ALTERNATES = [
    ("alt_car", 3, "an automobile", "synonym",
     "'automobile' and 'car' are standard dictionary synonyms for a passenger motor vehicle."),
    ("alt_bicycle", 4, "a push bike", "synonym",
     "'push bike' is a (British) synonym for a pedal bicycle."),
    ("alt_dog", 1, "a puppy", "hyponym",
     "'puppy' denotes a young dog, a narrower concept; NOT a strict synonym."),
]

BASE_PARAMS = {"recall": 0.85, "fp_rate": 0.6, "temperature": 1.0, "bias": 0.0}
# Parameters for the target category under each alternate prompt (arbitrary, planted).
ALT_PARAMS = {
    "alt_car": {"recall": 0.70, "fp_rate": 0.9, "temperature": 1.8, "bias": 0.8},
    "alt_bicycle": dict(BASE_PARAMS),
    "alt_dog": {"recall": 0.75, "fp_rate": 0.7, "temperature": 0.6, "bias": -0.5},
}

IMG_W, IMG_H = 640, 480


def _rand_box(rng, min_size=30, max_size=200) -> List[float]:
    w = rng.uniform(min_size, max_size)
    h = rng.uniform(min_size, max_size)
    x = rng.uniform(0, IMG_W - w)
    y = rng.uniform(0, IMG_H - h)
    return [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]


def _jitter(rng, box, scale) -> List[float]:
    x, y, w, h = box
    nx = x + rng.normal(0, scale * w)
    ny = y + rng.normal(0, scale * h)
    nw = max(2.0, w * np.exp(rng.normal(0, scale)))
    nh = max(2.0, h * np.exp(rng.normal(0, scale)))
    return [round(float(v), 2) for v in (nx, ny, nw, nh)]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _category_detections(rng, pid, cat, par, objects, n_images) -> List[dict]:
    """Detections of one category under one prompt set."""
    out = []
    for iid, _aid, c, box, diff in objects:
        if c != cat:
            continue
        if rng.random() > _sigmoid(np.log(par["recall"] / (1 - par["recall"])) - 0.7 * diff):
            continue  # missed object
        poor = rng.random() < 0.10
        dbox = _jitter(rng, box, 0.35 if poor else 0.04)
        z = 1.5 - 0.8 * diff + rng.normal(0, 0.8) - (1.0 if poor else 0.0)
        score = float(_sigmoid(par["temperature"] * z + par["bias"]))
        out.append({"image_id": iid, "prompt_id": pid, "category_id": cat, "bbox": dbox, "score": round(score, 6)})
        if rng.random() < 0.08:  # duplicate of the same object, lower score
            out.append({"image_id": iid, "prompt_id": pid, "category_id": cat, "bbox": _jitter(rng, box, 0.05),
                        "score": round(score * rng.uniform(0.4, 0.95), 6)})
    for iid in range(1, n_images + 1):
        for _ in range(rng.poisson(par["fp_rate"])):
            z = -1.5 + rng.normal(0, 1.0)
            out.append({"image_id": iid, "prompt_id": pid, "category_id": cat, "bbox": _rand_box(rng, 20, 150),
                        "score": round(float(_sigmoid(par["temperature"] * z + par["bias"])), 6)})
    return out


def generate(n_images: int = 400, seed: int = 0) -> Dict[str, dict]:
    rng = np.random.default_rng(seed)
    images, annotations, objects = [], [], []
    ann_id = 1
    for iid in range(1, n_images + 1):
        images.append({"id": iid, "width": IMG_W, "height": IMG_H, "file_name": f"synthetic_{iid:05d}.jpg"})
        for _ in range(rng.integers(0, 5)):
            cat = int(rng.choice([c for c, _ in CATEGORIES]))
            box = _rand_box(rng)
            crowd = int(rng.random() < 0.03)
            annotations.append({"id": ann_id, "image_id": iid, "category_id": cat, "bbox": box,
                                "iscrowd": crowd, "area": round(box[2] * box[3], 2)})
            if not crowd:
                objects.append((iid, ann_id, cat, box, float(rng.normal())))
            ann_id += 1

    render = lambda e: TEMPLATE.replace("{expression}", e)  # noqa: E731
    prompt_sets = [{"id": "base", "description": "template 'a photo of {expression}', canonical names",
                    "category_prompts": {str(c): render(BASE_EXPRESSIONS[c]) for c, _ in CATEGORIES}}]
    contrasts = []
    for pid, cat, expr, rel, why in ALTERNATES:
        cp = {str(c): render(BASE_EXPRESSIONS[c]) for c, _ in CATEGORIES}
        cp[str(cat)] = render(expr)
        prompt_sets.append({"id": pid, "description": f"base with category {cat} changed to '{expr}'",
                            "category_prompts": cp})
        contrasts.append({"contrast_id": f"{BASE_EXPRESSIONS[cat].split(' ', 1)[1]}__{expr.split(' ', 1)[1]}".replace(" ", "_"),
                          "canonical_prompt_set": "base", "alternate_prompt_set": pid,
                          "target_category_id": cat, "canonical_expression": BASE_EXPRESSIONS[cat],
                          "alternate_expression": expr, "template": TEMPLATE, "relation": rel,
                          "justification": why})

    base_by_cat = {c: _category_detections(rng, "base", c, BASE_PARAMS, objects, n_images) for c, _ in CATEGORIES}
    detections = [d for c, _ in CATEGORIES for d in base_by_cat[c]]
    for pid, cat, _e, _r, _w in ALTERNATES:
        for c, _ in CATEGORIES:
            if c == cat:
                detections += _category_detections(rng, pid, c, ALT_PARAMS[pid], objects, n_images)
            else:  # unchanged query -> identical detections (idealised)
                detections += [dict(d, prompt_id=pid) for d in base_by_cat[c]]

    gt = {"info": {"description": "Synthetic smoke-test dataset (NOT real data)", "seed": seed},
          "images": images, "categories": [{"id": c, "name": n} for c, n in CATEGORIES],
          "annotations": annotations}
    dets = {"meta": {"detector": "synthetic-generator", "synthetic": True, "seed": seed,
                     "inference_mode": "synthetic_generator",
                     "category_order": sorted(c for c, _ in CATEGORIES),
                     "prompt_texts": {p["id"]: dict(p["category_prompts"]) for p in prompt_sets},
                     "generator_params": {"base": BASE_PARAMS, "alternate_target_category": ALT_PARAMS},
                     "score_threshold": 0.0, "top_k_per_category": None, "cap_policy": "none",
                     "image_ids": [im["id"] for im in images],
                     "prompt_ids": [p["id"] for p in prompt_sets]},
            "detections": detections}
    return {"ground_truth.json": gt, "prompts.json": {"prompt_sets": prompt_sets},
            "contrasts.json": {"contrasts": contrasts}, "detections.json": dets}


def write(out_dir: str | Path, n_images: int = 400, seed: int = 0) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, obj in generate(n_images, seed).items():
        p = out_dir / name
        p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
        paths.append(p)
    return paths
