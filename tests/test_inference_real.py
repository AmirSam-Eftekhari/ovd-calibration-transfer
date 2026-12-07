"""OPT-IN real-model check (downloads OWLv2; needs torch, transformers, pillow).

Skipped unless OVD_RUN_REAL_MODEL=1. It has NOT been run in the development
environment. Run it on a machine with the optional dependencies:

    OVD_RUN_REAL_MODEL=1 python -m pytest -v tests/test_inference_real.py
"""
import importlib.util
import json
import os

import pytest

RUN = os.environ.get("OVD_RUN_REAL_MODEL") == "1"
HAVE_DEPS = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "PIL"))

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(not RUN, reason="real-model test is opt-in: set OVD_RUN_REAL_MODEL=1"),
    pytest.mark.skipif(not HAVE_DEPS, reason="torch/transformers/pillow not installed"),
]


def test_owlv2_runs_on_non_square_images_and_guard_passes(tmp_path):
    from PIL import Image

    from ovd_calib.inference import run_owlv2

    sizes = {1: (640, 360), 2: (360, 640), 3: (512, 512)}
    gt = {"images": [{"id": i, "width": w, "height": h, "file_name": f"{i}.png"} for i, (w, h) in sizes.items()],
          "categories": [{"id": 1, "name": "car"}], "annotations": []}
    prompts = {"prompt_sets": [{"id": "base", "category_prompts": {"1": "a photo of a car"}},
                               {"id": "alt", "category_prompts": {"1": "a photo of an automobile"}}]}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "p.json").write_text(json.dumps(prompts))
    for i, (w, h) in sizes.items():
        Image.new("RGB", (w, h), (120, 120, 120)).save(tmp_path / f"{i}.png")
    out = run_owlv2(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), str(tmp_path), str(tmp_path / "d.json"),
                    score_threshold=0.0, top_k_per_category=5)
    meta = json.loads(out.read_text())["meta"]
    assert meta["image_ids"] == [1, 2, 3] and "transformers_version" in meta
