"""MOCKED inference tests: no model is downloaded and torch is not required.

The mock processor emulates the documented behaviour of current Hugging Face
OWLv2 post-processing (per-box arg-max over queries, sigmoid scores,
``pred_boxes`` normalised to the padded square and rescaled by
max(height, width) for ``target_sizes=[(height, width)]``). These tests check
OUR code around the model. Real-model behaviour is covered only by the opt-in
``test_inference_real.py`` (skipped unless OVD_RUN_REAL_MODEL=1).
"""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from ovd_calib.errors import ConfigError, ValidationError
from ovd_calib.inference import convert_results, run_inference, verify_padding_aware_postprocess
from ovd_calib.io import load_detections, load_ground_truth, load_prompt_sets
from ovd_calib.sampling import sample_image_ids


# ------------------------------------------------------------------ mocks --- #
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def hf_padding_aware_post_process(outputs, threshold, target_sizes):
    """Emulates current HF Owlv2ImageProcessor.post_process_object_detection."""
    results = []
    for b, (h, w) in enumerate(target_sizes):
        logits = np.asarray(outputs.logits[b], dtype=float)
        probs = _sigmoid(logits)
        scores, labels = probs.max(axis=1), probs.argmax(axis=1)
        cx, cy, bw, bh = np.asarray(outputs.pred_boxes[b], dtype=float).reshape(-1, 4).T
        side = max(h, w)
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1) * side
        keep = scores > threshold
        results.append({"scores": scores[keep], "labels": labels[keep], "boxes": boxes[keep]})
    return results


def legacy_post_process(outputs, threshold, target_sizes):
    """Emulates OLD, non-padding-aware behaviour (x scaled by w, y by h)."""
    results = []
    for b, (h, w) in enumerate(target_sizes):
        logits = np.asarray(outputs.logits[b], dtype=float)
        probs = _sigmoid(logits)
        cx, cy, bw, bh = np.asarray(outputs.pred_boxes[b], dtype=float).reshape(-1, 4).T
        boxes = np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], axis=1)
        keep = probs.max(axis=1) > threshold
        results.append({"scores": probs.max(axis=1)[keep], "labels": probs.argmax(axis=1)[keep], "boxes": boxes[keep]})
    return results


class MockInputs(dict):
    def __init__(self, texts, image):
        super().__init__(texts=texts, image=image)
        self.device = None

    def to(self, device):
        self.device = device
        return self


class MockProcessor:
    def __init__(self, post_process=hf_padding_aware_post_process):
        self.calls = []
        self.target_sizes = []
        self.thresholds = []

        def pp(outputs, threshold, target_sizes):
            self.target_sizes.append(list(target_sizes))
            self.thresholds.append(threshold)
            return post_process(outputs, threshold, target_sizes)

        self.image_processor = SimpleNamespace(post_process_object_detection=pp)

    def __call__(self, text, images, return_tensors):
        assert return_tensors == "pt" and len(text) == 1
        self.calls.append((tuple(text[0]), images.name))
        return MockInputs(text[0], images)


class MockModel:
    """script(texts, image) -> list of (pixel_box_xyxy_in_original_image, query_index, logit)."""

    def __init__(self, script):
        self.script = script
        self.n_calls = 0

    def __call__(self, texts, image):
        self.n_calls += 1
        w, h = image.size
        side = max(w, h)
        dets = self.script(texts, image)
        n_q = len(texts)
        if not dets:
            return SimpleNamespace(logits=[np.zeros((0, n_q))], pred_boxes=[np.zeros((0, 4))])
        logits, boxes = [], []
        for (x1, y1, x2, y2), q, logit in dets:
            row = np.full(n_q, -20.0)
            row[q] = logit
            logits.append(row)
            boxes.append([(x1 + x2) / 2 / side, (y1 + y2) / 2 / side, (x2 - x1) / side, (y2 - y1) / side])
        return SimpleNamespace(logits=[np.array(logits)], pred_boxes=[np.array(boxes)])


class MockImage:
    def __init__(self, name, w, h):
        self.name, self.size = name, (w, h)


# --------------------------------------------------------------- fixtures --- #
SIZES = {1: (640, 480), 2: (480, 640), 3: (500, 500), 4: (800, 200)}  # landscape, portrait, square, wide


@pytest.fixture
def setup(tmp_path):
    gt = {
        "images": [{"id": i, "width": w, "height": h, "file_name": f"img{i}.jpg"} for i, (w, h) in SIZES.items()],
        "categories": [{"id": 3, "name": "car"}, {"id": 7, "name": "cat"}, {"id": 1, "name": "dog"}],
        "annotations": [],
    }
    prompts = {"prompt_sets": [
        {"id": "base", "category_prompts": {"1": "a photo of a dog", "3": "a photo of a car", "7": "a photo of a cat"}},
        {"id": "alt_car", "category_prompts": {"1": "a photo of a dog", "3": "a photo of an automobile",
                                               "7": "a photo of a cat"}},
    ]}
    (tmp_path / "gt.json").write_text(json.dumps(gt))
    (tmp_path / "prompts.json").write_text(json.dumps(prompts))
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for i in SIZES:
        (img_dir / f"img{i}.jpg").write_bytes(b"")  # content never read: loader is mocked

    def loader(path):
        i = int(path.stem[3:])
        return MockImage(path.name, *SIZES[i])

    return SimpleNamespace(root=tmp_path, gt=str(tmp_path / "gt.json"), prompts=str(tmp_path / "prompts.json"),
                           img_dir=str(img_dir), out=str(tmp_path / "dets.json"), loader=loader)


def _run(s, script, processor=None, **kw):
    """Original-mode (max_class_postprocess) regression helper."""
    proc = processor or MockProcessor()
    model = MockModel(script)
    kw.setdefault("inference_mode", "max_class_postprocess")
    path = run_inference(s.gt, s.prompts, s.img_dir, s.out, proc, model, image_loader=s.loader, **kw)
    return json.loads(path.read_text()), proc, model


# ------------------------------------------------------------------ tests --- #
def test_target_sizes_are_original_height_width(setup):
    out, proc, _ = _run(setup, lambda t, im: [])
    expected = [[(SIZES[i][1], SIZES[i][0])] for i in sorted(SIZES) for _ in ("base", "alt_car")]
    assert proc.target_sizes == expected  # (height, width), never (side, side)


@pytest.mark.parametrize("image_id, box", [
    (1, (500.0, 300.0, 630.0, 470.0)),  # landscape, near bottom-right corner
    (2, (10.0, 500.0, 470.0, 630.0)),   # portrait, near the bottom
    (3, (100.0, 50.0, 400.0, 450.0)),   # square
    (4, (700.0, 20.0, 790.0, 190.0)),   # very wide
])
def test_output_coordinates_in_original_pixels(setup, image_id, box):
    def script(texts, im):
        return [(box, 0, 5.0)] if im.name == f"img{image_id}.jpg" else []

    out, _, _ = _run(setup, script, prompt_ids=["base"])
    (d,) = out["detections"]
    x1, y1, x2, y2 = box
    assert d["image_id"] == image_id
    np.testing.assert_allclose(d["bbox"], [x1, y1, x2 - x1, y2 - y1], atol=1e-6)
    assert out["meta"]["filter_stats"]["base"]["n_kept_partially_outside"] == 0


def test_query_label_maps_to_category_ids_in_sorted_order(setup):
    seen_texts = []

    def script(texts, im):
        seen_texts.append(tuple(texts))
        # query 0 -> category 1 (dog), 1 -> 3 (car), 2 -> 7 (cat)
        return [((0, 0, 10, 10), 0, 3.0), ((20, 20, 40, 40), 1, 2.0), ((50, 50, 90, 90), 2, 1.0)]

    out, _, _ = _run(setup, script, prompt_ids=["base"], max_images=1, seed=0)
    by_cat = {d["category_id"]: d for d in out["detections"]}
    assert set(by_cat) == {1, 3, 7}
    np.testing.assert_allclose(by_cat[1]["bbox"], [0, 0, 10, 10], atol=1e-9)
    np.testing.assert_allclose(by_cat[7]["bbox"], [50, 50, 40, 40], atol=1e-9)
    assert seen_texts[0] == ("a photo of a dog", "a photo of a car", "a photo of a cat")
    assert out["meta"]["category_order"] == [1, 3, 7]


def test_per_category_cap_does_not_suppress_other_categories(setup):
    def script(texts, im):
        cars = [((10 * i, 0, 10 * i + 8, 8), 1, 4.0 - 0.1 * i) for i in range(10)]  # high scores
        cats = [((0, 100, 30, 130), 2, -1.0), ((40, 100, 70, 130), 2, -1.5)]        # low scores
        return cars + cats

    out, _, _ = _run(setup, script, prompt_ids=["base"], top_k_per_category=3, max_images=1, seed=1)
    cats = [d["category_id"] for d in out["detections"]]
    assert cats.count(3) == 3 and cats.count(7) == 2
    car_scores = [d["score"] for d in out["detections"] if d["category_id"] == 3]
    assert car_scores == sorted(car_scores, reverse=True) and car_scores[0] == pytest.approx(_sigmoid(4.0))
    st = out["meta"]["filter_stats"]["base"]
    assert st["n_truncated_by_cap"] == 7 and st["n_written"] == 5
    assert out["meta"]["cap_policy"] == "per_image_per_category" and out["meta"]["top_k_per_category"] == 3


def test_cap_can_be_disabled(setup):
    def script(texts, im):
        # 150 boxes on a 15 x 10 grid, all inside every test image (>= 200 px each side)
        return [((12 * (i % 15), 12 * (i // 15), 12 * (i % 15) + 8, 12 * (i // 15) + 8), 1, 2.0)
                for i in range(150)]

    out, _, _ = _run(setup, script, prompt_ids=["base"], top_k_per_category=None, max_images=1, seed=1)
    assert len(out["detections"]) == 150 and out["meta"]["cap_policy"] == "none"


def test_prompt_set_consistency(setup):
    out, proc, model = _run(setup, lambda t, im: [((1, 1, 20, 20), 1, 1.0)], score_threshold=0.05)
    images = sorted(SIZES)
    assert [c[1] for c in proc.calls] == [f"img{i}.jpg" for i in images for _ in range(2)]
    base_calls = [c[0] for c in proc.calls[0::2]]
    alt_calls = [c[0] for c in proc.calls[1::2]]
    for b, a in zip(base_calls, alt_calls):
        assert b[0] == a[0] and b[2] == a[2] and b[1] != a[1]  # only the car query differs
    assert set(proc.thresholds) == {0.05}
    m = out["meta"]
    assert m["prompt_ids"] == ["base", "alt_car"] and m["image_ids"] == images
    counts = {p: sum(d["prompt_id"] == p for d in out["detections"]) for p in m["prompt_ids"]}
    assert counts["base"] == counts["alt_car"] == len(images)
    assert model.n_calls == 2 * len(images)


def test_empty_outputs_still_record_images_and_validate(setup):
    out, _, _ = _run(setup, lambda t, im: [])
    assert out["detections"] == [] and out["meta"]["image_ids"] == sorted(SIZES)
    gt = load_ground_truth(setup.gt)
    ps = load_prompt_sets(setup.prompts, gt.categories)
    d = load_detections(setup.out, gt, ps)
    assert len(d.table) == 0 and list(d.image_ids) == sorted(SIZES)


def test_written_file_passes_pipeline_validation(setup):
    _run(setup, lambda t, im: [((5, 5, 50, 60), 1, 2.0), ((0, 0, 10, 10), 2, 0.0)])
    gt = load_ground_truth(setup.gt)
    d = load_detections(setup.out, gt, load_prompt_sets(setup.prompts, gt.categories))
    assert len(d.table) == 2 * 2 * len(SIZES)


def test_invalid_image_path_fails_before_any_model_call(setup):
    (setup.root / "images" / "img3.jpg").unlink()
    model = MockModel(lambda t, im: [])
    with pytest.raises(ValidationError, match="not found"):
        run_inference(setup.gt, setup.prompts, setup.img_dir, setup.out, MockProcessor(), model,
                      inference_mode="max_class_postprocess", image_loader=setup.loader)
    assert model.n_calls == 0
    with pytest.raises(ValidationError, match="image directory not found"):
        run_inference(setup.gt, setup.prompts, str(setup.root / "nope"), setup.out, MockProcessor(), model,
                      inference_mode="max_class_postprocess", image_loader=setup.loader)


def test_boxes_in_padding_dropped_partial_kept_unclipped(setup):
    def script(texts, im):
        if im.name != "img1.jpg":  # 640x480 landscape: padded rows 480..640
            return []
        return [((100, 500, 200, 600), 1, 2.0),   # entirely in padding -> dropped
                ((600, 400, 660, 520), 1, 2.0),   # crosses right/bottom border -> kept as is
                ((10, 10, 10, 30), 1, 2.0)]       # zero width -> dropped

    out, _, _ = _run(setup, script, prompt_ids=["base"])
    (d,) = out["detections"]
    np.testing.assert_allclose(d["bbox"], [600, 400, 60, 120])  # NOT clipped
    st = out["meta"]["filter_stats"]["base"]
    assert st == {"n_raw_boxes": 3, "n_dropped_degenerate": 1, "n_dropped_outside_image": 1,
                  "n_kept_partially_outside": 1, "n_truncated_by_cap": 0, "n_written": 1}


def test_out_of_range_label_raises():
    with pytest.raises(RuntimeError, match="out of range"):
        convert_results({"scores": [0.5], "labels": [3], "boxes": [[0, 0, 1, 1]]}, [1, 2, 3], (10, 10), None)
    with pytest.raises(RuntimeError, match="mismatched"):
        convert_results({"scores": [0.5], "labels": [], "boxes": [[0, 0, 1, 1]]}, [1], (10, 10), None)


def test_seeded_sampling_used(setup):
    out, proc, _ = _run(setup, lambda t, im: [], max_images=2, seed=11)
    assert out["meta"]["image_ids"] == sample_image_ids(SIZES, 2, 11)
    assert out["meta"]["sampling_seed"] == 11 and out["meta"]["max_images"] == 2
    with pytest.raises(ConfigError, match="exceeds"):
        _run(setup, lambda t, im: [], max_images=99)


@pytest.mark.parametrize("kw", [{"score_threshold": 1.5}, {"top_k_per_category": 0},
                                {"top_k_per_category": True}, {"prompt_ids": ["zzz"]}])
def test_invalid_inference_arguments(setup, kw):
    with pytest.raises((ConfigError, ValidationError)):
        _run(setup, lambda t, im: [], **kw)


def test_padding_guard_accepts_padding_aware_and_rejects_legacy():
    make = lambda logits, boxes: SimpleNamespace(logits=np.array(logits), pred_boxes=np.array(boxes))  # noqa: E731
    verify_padding_aware_postprocess(hf_padding_aware_post_process, make)
    with pytest.raises(RuntimeError, match="not padding-aware"):
        verify_padding_aware_postprocess(legacy_post_process, make)


def test_legacy_side_side_vs_hw_equivalence_documented():
    """With padding-aware post-processing, (h, w) gives max(h, w) scaling, i.e. the
    same boxes the old (side, side) workaround produced; with legacy behaviour
    (h, w) would be WRONG for non-square images -> hence the runtime guard."""
    make = lambda logits, boxes: SimpleNamespace(logits=np.array(logits), pred_boxes=np.array(boxes))  # noqa: E731
    o = make([[[5.0]]], [[[0.5, 0.25, 0.5, 0.5]]])
    hw = hf_padding_aware_post_process(o, 0.0, [(100, 200)])[0]["boxes"][0]
    legacy_hw = legacy_post_process(o, 0.0, [(100, 200)])[0]["boxes"][0]
    np.testing.assert_allclose(hw, [50, 0, 150, 100])
    assert not np.allclose(legacy_hw, hw)
    assert all(math.isfinite(v) for v in hw)


# ----------------------- original-mode regression (v0.4) ----------------------- #
def test_mode_is_required_and_recorded(setup):
    with pytest.raises(ConfigError, match="no default"):
        run_inference(setup.gt, setup.prompts, setup.img_dir, setup.out, MockProcessor(),
                      MockModel(lambda t, im: []), inference_mode=None, image_loader=setup.loader)
    out, _, _ = _run(setup, lambda t, im: [((1, 1, 20, 20), 1, 1.0)])
    m = out["meta"]
    assert m["inference_mode"] == "max_class_postprocess"
    assert m["prompt_texts"]["alt_car"]["3"] == "a photo of an automobile"
    assert set(m["filter_stats"]["base"]) == {"n_raw_boxes", "n_dropped_degenerate", "n_dropped_outside_image",
                                              "n_kept_partially_outside", "n_truncated_by_cap", "n_written"}
    assert all("query_index" not in d for d in out["detections"])  # original schema unchanged


def test_original_mode_has_cross_class_competition():
    """Documents the confound that motivated independent_class_queries: with the HF
    max over classes, raising class A's logit on a query removes that query from class B."""
    make = lambda logits, boxes: SimpleNamespace(logits=np.array(logits), pred_boxes=np.array(boxes))  # noqa: E731
    box = [[[0.5, 0.5, 0.2, 0.2]]]
    before = hf_padding_aware_post_process(make([[[2.0, 1.0]]], box), 0.01, [(100, 100)])[0]
    after = hf_padding_aware_post_process(make([[[5.0, 1.0]]], box), 0.01, [(100, 100)])[0]  # only class 0 changed
    assert list(before["labels"]) == [0] and list(after["labels"]) == [0]
    # class 1 never receives this query in either case, and its raw score (sigmoid(1.0)) is lost.
    assert len(before["scores"]) == 1 and len(after["scores"]) == 1
    swapped = hf_padding_aware_post_process(make([[[0.5, 1.0]]], box), 0.01, [(100, 100)])[0]
    assert list(swapped["labels"]) == [1]  # lowering class 0 flips the query to class 1
