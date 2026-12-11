"""OPT-IN real-model check (downloads OWLv2; needs torch, transformers, pillow).

Skipped unless OVD_RUN_REAL_MODEL=1. Not runnable in the development sandbox (no torch /
transformers / model). Run on a machine with the optional dependencies (add -s to see the report):

    OVD_RUN_REAL_MODEL=1 python -m pytest -v -s tests/test_inference_real.py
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
                    inference_mode="max_class_postprocess", score_threshold=0.0, top_k_per_category=5)
    meta = json.loads(out.read_text())["meta"]
    assert meta["image_ids"] == [1, 2, 3] and "transformers_version" in meta


SIZES = {1: (640, 360), 2: (360, 640)}
BASE = {"1": "a photo of a car", "2": "a photo of a cat"}
ALT = {"1": "a photo of an automobile", "2": "a photo of a cat"}
MODEL = "google/owlv2-base-patch16-ensemble"


def _noise_images(tmp_path):
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(0)
    for i, (w, h) in SIZES.items():
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(tmp_path / f"{i}.png")


def _token_ids(processor, prompts):
    out = processor(text=[[prompts["1"], prompts["2"]]], return_tensors="pt")["input_ids"]
    return out[0].tolist(), out[1].tolist()


def test_independent_mode_real_model_class_invariance(tmp_path):
    """Real OWLv2, independent_class_queries: changing the prompt of class 1 ("car" -> "automobile")
    must leave the NON-target class 2 ("cat") unchanged across the two prompt sets: identical query
    indices, scores within SCORE_ATOL, and all four box coordinates (x1, y1, x2, y2) within BOX_ATOL_PX
    (tests/real_model_checks.py documents the tolerances).

    Non-vacuity is established by: (1) the tokenized inputs of the changed prompt differ while those
    of the non-target prompt are identical; (2) non-target detections exist; (3) the non-target
    comparison of query indices, scores and boxes succeeds. There is deliberately NO assertion that
    the target class's scores change by more than a fixed threshold: on random-noise images that is
    not a justified expectation (see test_real_model_target_logit_report for measurements).

    NOT checked here: agreement with Hugging Face post-processing of real-model outputs.
    """
    from transformers import Owlv2Processor

    from real_model_checks import assert_class_invariant

    from ovd_calib.inference import run_owlv2

    proc = Owlv2Processor.from_pretrained(MODEL)
    (t1_base, t2_base), (t1_alt, t2_alt) = _token_ids(proc, BASE), _token_ids(proc, ALT)
    assert t1_base != t1_alt, "tokenized 'car' and 'automobile' prompts are identical; test would be vacuous"
    assert t2_base == t2_alt, "non-target prompt tokenizes differently between conditions"

    gt = {"images": [{"id": i, "width": w, "height": h, "file_name": f"{i}.png"} for i, (w, h) in SIZES.items()],
          "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "cat"}], "annotations": []}
    prompts = {"prompt_sets": [{"id": "base", "category_prompts": BASE}, {"id": "alt", "category_prompts": ALT}]}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "p.json").write_text(json.dumps(prompts))
    _noise_images(tmp_path)
    out = run_owlv2(str(tmp_path / "gt.json"), str(tmp_path / "p.json"), str(tmp_path), str(tmp_path / "d.json"),
                    inference_mode="independent_class_queries", score_threshold=0.0, top_k_per_category=None)
    d = json.loads(out.read_text())
    assert d["meta"]["inference_mode"] == "independent_class_queries"
    summary = assert_class_invariant(d["detections"], "base", "alt", category_id=2)
    assert summary["n_compared_queries"] > 0
    print("\nnon-target (class 2) invariance summary:", json.dumps(summary))


def test_real_model_target_logit_report(tmp_path):
    """Descriptive measurement (no target-sensitivity threshold): same images, same queries, raw
    pre-sigmoid logits for the target class (car vs automobile) and the non-target class (cat).
    Run with -s to see the report. Asserts only what is certain: token ids of the target prompt
    differ, those of the non-target prompt do not, and logits are finite and aligned.

    'Measurable' difference is defined relative to the same-run noise floor: the maximum
    |logit difference| of the non-target class, whose text is identical in both conditions. This is
    a reporting convention, not a pass/fail criterion."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(device).eval()
    (t1_base, t2_base), (t1_alt, t2_alt) = _token_ids(proc, BASE), _token_ids(proc, ALT)
    assert t1_base != t1_alt and t2_base == t2_alt
    _noise_images(tmp_path)

    def logits(prompts, img):
        inputs = proc(text=[[prompts["1"], prompts["2"]]], images=img, return_tensors="pt").to(device)
        with torch.inference_mode():
            return model(**inputs).logits[0].float().cpu().numpy()  # (queries, 2)

    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    report = {"device": device, "target_tokens_differ": True, "per_image": {}}
    for i in SIZES:
        img = Image.open(tmp_path / f"{i}.png").convert("RGB")
        lb, la = logits(BASE, img), logits(ALT, img)
        assert lb.shape == la.shape and np.isfinite(lb).all() and np.isfinite(la).all()
        dt, dn = np.abs(lb[:, 0] - la[:, 0]), np.abs(lb[:, 1] - la[:, 1])
        floor = float(dn.max())
        report["per_image"][str(i)] = {
            "n_queries": int(lb.shape[0]),
            "target_max_abs_logit_diff": float(dt.max()),
            "target_max_abs_sigmoid_diff": float(np.abs(sig(lb[:, 0]) - sig(la[:, 0])).max()),
            "nontarget_max_abs_logit_diff_noise_floor": floor,
            "nontarget_max_abs_sigmoid_diff": float(np.abs(sig(lb[:, 1]) - sig(la[:, 1])).max()),
            "target_queries_with_diff_above_noise_floor": int((dt > floor).sum()),
            "target_queries_with_nonzero_diff": int((dt > 0).sum()),
        }
    print("\nREAL-MODEL TARGET LOGIT REPORT (descriptive):", json.dumps(report, indent=2))
