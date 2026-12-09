"""Synthetic end-to-end data for ``independent_class_queries`` (MOCK model, not OWLv2).

Ground truth, prompt sets and contrasts come from :mod:`synthetic`. Detections are
produced by running the REAL ``run_inference`` independent-mode code path on a
mock model that emits raw logits / normalised padded-square boxes
(:mod:`mock_owl`). Planted distortions (arbitrary, synthetic) are attached to the
alternate prompt texts. Nothing here is an experimental result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np

from . import synthetic
from .inference import MODE_INDEPENDENT, run_inference
from .mock_owl import MockImage, MockProcessor, SyntheticRawOwl

TEXT_PARAMS = {  # prompt text -> (temperature, bias); everything else (1.0, 0.0)
    "a photo of an automobile": (1.8, 0.8),
    "a photo of a push bike": (1.0, 0.0),
    "a photo of a puppy": (0.6, -0.5),
}
SCORE_THRESHOLD = 0.05


def write(out_dir: str | Path, n_images: int = 250, seed: int = 0) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = synthetic.generate(n_images=n_images, seed=seed)
    paths = []
    for name in ("ground_truth.json", "prompts.json", "contrasts.json"):
        p = out_dir / name
        p.write_text(json.dumps(data[name], indent=1) + "\n", encoding="utf-8")
        paths.append(p)
    gt = data["ground_truth.json"]
    objects = {}  # image id -> [(category, bbox, difficulty)], difficulty deterministic per annotation id
    for a in gt["annotations"]:
        if not a.get("iscrowd", 0):
            diff = float(np.random.default_rng([seed, 7, a["id"]]).normal())
            objects.setdefault(a["image_id"], []).append((a["category_id"], a["bbox"], diff))
    cats = sorted(c["id"] for c in gt["categories"])
    model = SyntheticRawOwl(objects, cats, TEXT_PARAMS, seed=seed)
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
    names = {im["file_name"]: im["id"] for im in gt["images"]}

    def loader(path):
        iid = names[Path(path).name]
        return MockImage(Path(path).name, *sizes[iid], image_id=iid)

    det_path = out_dir / "detections.json"
    run_inference(
        str(out_dir / "ground_truth.json"), str(out_dir / "prompts.json"), str(out_dir / "images"),
        str(det_path), MockProcessor(), lambda **kw: model(kw["texts"], kw["image"]),
        inference_mode=MODE_INDEPENDENT, score_threshold=SCORE_THRESHOLD, top_k_per_category=None,
        seed=seed, contrasts=str(out_dir / "contrasts.json"), require_image_files=False,
        image_loader=loader, model_name="mock-owlv2-raw-logits (NOT OWLv2)",
        extra_meta={"synthetic": True, "mock_model": True, "generator_seed": seed,
                    "planted_text_params": {k: list(v) for k, v in TEXT_PARAMS.items()}},
    )
    paths.append(det_path)
    return paths
