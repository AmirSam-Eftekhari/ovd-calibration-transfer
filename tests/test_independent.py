"""Tests for the independent_class_queries inference mode (MOCKED logits/boxes; no model download).

Core property under test: for a fixed image, checkpoint and query, changing the prompt
of class A must not change the raw scores or boxes of any other class B.
"""
import json
import time
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

from ovd_calib.errors import ConfigError, ValidationError
from ovd_calib.independent import (
    INDEP_FILTER_KEYS,
    candidates_to_detections,
    independent_class_candidates,
    scale_boxes_padded,
    to_numpy,
)
from ovd_calib.inference import (
    _GUARD_CASES,
    MODE_INDEPENDENT,
    run_inference,
    verify_independent_matches_reference,
)
from ovd_calib.io import load_detections, load_ground_truth, load_prompt_sets
from ovd_calib.mock_owl import MockImage, MockProcessor


def by_class(c):
    """class_index -> list of (query_index, score, xyxy tuple)."""
    out = {}
    for q, k, s, b in zip(c.query_index, c.class_index, c.score, c.xyxy):
        out.setdefault(int(k), []).append((int(q), float(s), tuple(b)))
    return out


# --------------------------------------------------------------- core ------- #
def test_no_max_over_classes_and_box_shared_across_classes():
    logits = np.array([[2.0, 1.0, -1.0]])             # ONE query, three classes
    boxes = np.array([[0.5, 0.5, 0.2, 0.2]])
    c, st = independent_class_candidates(logits, boxes, (100, 100), 0.01)
    assert sorted(c.class_index.tolist()) == [0, 1, 2]          # candidate for every class
    np.testing.assert_allclose(sorted(c.score), sorted(expit([2.0, 1.0, -1.0])))
    assert (c.query_index == 0).all()
    assert (c.xyxy == c.xyxy[0]).all()                           # same box for every class
    np.testing.assert_allclose(c.xyxy[0], [40, 40, 60, 60])
    assert st["n_query_class_pairs"] == 3 and st["n_written"] == 3 and st["n_queries"] == 1


def test_changing_class_a_does_not_change_class_b():
    rng = np.random.default_rng(0)
    q, n_c = 300, 5
    logits = rng.normal(-2, 2, (q, n_c))
    boxes = np.column_stack([rng.uniform(.2, .7, q), rng.uniform(.2, .7, q),
                             rng.uniform(.05, .2, q), rng.uniform(.05, .2, q)])
    base, _ = independent_class_candidates(logits, boxes, (640, 480), 0.05)
    for a in range(n_c):
        mod = logits.copy()
        mod[:, a] = rng.normal(3, 3, q)                          # arbitrary new prompt for class a
        new, _ = independent_class_candidates(mod, boxes, (640, 480), 0.05)
        b0, b1 = by_class(base), by_class(new)
        for b in range(n_c):
            if b != a:
                assert b0.get(b, []) == b1.get(b, []), f"class {b} changed when class {a} changed"
        assert b0.get(a, []) != b1.get(a, [])                    # the test is able to detect change


def test_class_index_maps_to_category_ids_in_given_order():
    logits = np.array([[3.0, -9.0, -9.0], [-9.0, 3.0, -9.0], [-9.0, -9.0, 3.0]])
    boxes = np.array([[.2, .2, .1, .1], [.5, .5, .1, .1], [.8, .8, .1, .1]])
    c, _ = independent_class_candidates(logits, boxes, (100, 100), 0.5)
    dets = candidates_to_detections(c, [1, 3, 7], image_id=9, prompt_id="p")
    assert [(d["category_id"], d["query_index"]) for d in dets] == [(1, 0), (3, 1), (7, 2)]
    assert all(d["image_id"] == 9 and d["prompt_id"] == "p" for d in dets)


def test_deterministic():
    rng = np.random.default_rng(1)
    lg, bx = rng.normal(-2, 2, (200, 4)), rng.uniform(.1, .9, (200, 4)) * [1, 1, .2, .2]
    a = independent_class_candidates(lg, bx, (500, 300), 0.05, 7)
    b = independent_class_candidates(lg, bx, (500, 300), 0.05, 7)
    assert a[1] == b[1]
    for f in ("query_index", "class_index", "score", "xyxy"):
        np.testing.assert_array_equal(getattr(a[0], f), getattr(b[0], f))


@pytest.mark.parametrize("which, val", [("logits", np.nan), ("logits", np.inf), ("logits", -np.inf),
                                        ("boxes", np.nan), ("boxes", np.inf)])
def test_non_finite_raises(which, val):
    lg, bx = np.zeros((3, 2)), np.full((3, 4), 0.5)
    (lg if which == "logits" else bx)[1, 1 if which == "logits" else 2] = val
    with pytest.raises(RuntimeError, match="non-finite"):
        independent_class_candidates(lg, bx, (100, 100), 0.01)


def test_invalid_boxes_handled_identically_for_every_class():
    # 640x480 landscape: padded square side 640, rows y >= 480 are padding.
    boxes = np.array([
        [0.5, 0.5, 0.0, 0.2],        # zero width -> degenerate
        [0.5, 0.9, 0.1, 0.1],        # y in [0.85, 0.95]*640 = [544, 608] -> entirely in padding
        [0.95, 0.7, 0.2, 0.2],       # crosses right and bottom border -> kept, unclipped
        [0.3, 0.3, 0.1, 0.1],        # fine
    ])
    logits = np.full((4, 3), 2.0)
    c, st = independent_class_candidates(logits, boxes, (640, 480), 0.01)
    assert st["n_candidates"] == 12
    assert st["n_dropped_degenerate"] == 3 and st["n_dropped_outside_image"] == 3
    assert st["n_kept_partially_outside"] == 3 and st["n_written"] == 6
    for k, rows in by_class(c).items():
        assert [r[0] for r in rows] == [2, 3] or [r[0] for r in rows] == [3, 2]
    partial = c.xyxy[c.query_index == 2][0]
    np.testing.assert_allclose(partial, [(0.95 - .1) * 640, (0.7 - .1) * 640, (0.95 + .1) * 640, (0.7 + .1) * 640])
    assert partial[2] > 640 and partial[3] > 480                # NOT clipped


@pytest.mark.parametrize("size, cxcywh, expected_xyxy", [
    ((200, 100), (0.5, 0.25, 0.5, 0.5), (50, 0, 150, 100)),     # landscape (w=200, h=100)
    ((100, 200), (0.25, 0.5, 0.5, 0.5), (0, 50, 100, 150)),     # portrait
    ((150, 150), (0.5, 0.5, 0.2, 0.4), (60, 45, 90, 105)),      # square
    ((800, 200), (0.5, 0.1, 0.25, 0.1), (300, 40, 500, 120)),   # very wide (side 800)
    ((200, 800), (0.1, 0.5, 0.1, 0.25), (40, 300, 120, 500)),   # very tall (side 800)
])
def test_landscape_portrait_square_scaling(size, cxcywh, expected_xyxy):
    c, _ = independent_class_candidates(np.array([[4.0, 4.0]]), np.array([cxcywh]), size, 0.5)
    assert len(c) == 2
    np.testing.assert_allclose(c.xyxy, [expected_xyxy] * 2, atol=1e-9)
    np.testing.assert_allclose(scale_boxes_padded(np.array([cxcywh]), size)[0], expected_xyxy, atol=1e-9)


def test_scaling_matches_guard_cases():
    for (h, w), cxcywh, expected in _GUARD_CASES:
        np.testing.assert_allclose(scale_boxes_padded(np.array([cxcywh]), (w, h))[0], expected, atol=1e-9)


def test_empty_and_low_confidence():
    c, st = independent_class_candidates(np.zeros((0, 3)), np.zeros((0, 4)), (100, 100), 0.01)
    assert len(c) == 0 and st["n_written"] == 0 and st["n_queries"] == 0
    assert candidates_to_detections(c, [1, 2, 3], 1, "p") == []
    low = np.full((5, 2), -12.0)                                 # sigmoid ~ 6e-6
    c, st = independent_class_candidates(low, np.full((5, 4), 0.3), (100, 100), 0.01)
    assert len(c) == 0 and st["n_below_threshold"] == 10 and st["n_candidates"] == 0


def test_threshold_is_strict():
    c, _ = independent_class_candidates(np.array([[0.0, 0.1]]), np.array([[.5, .5, .2, .2]]), (100, 100), 0.5)
    assert c.class_index.tolist() == [1]                         # sigmoid(0) == 0.5 is not > 0.5
    c, _ = independent_class_candidates(np.array([[-30.0]]), np.array([[.5, .5, .2, .2]]), (100, 100), 0.0)
    assert len(c) == 1                                           # threshold 0 keeps every positive score


def test_per_class_cap_cannot_suppress_other_classes():
    q = 10
    logits = np.column_stack([np.linspace(4, 3, q), np.full(q, -1.0)])      # class 0 high, class 1 low
    boxes = np.column_stack([np.linspace(.1, .8, q), np.full(q, .5), np.full(q, .05), np.full(q, .05)])
    c, st = independent_class_candidates(logits, boxes, (100, 100), 0.01, top_k_per_category=3)
    b = by_class(c)
    assert len(b[0]) == 3 and len(b[1]) == 3                    # each class keeps ITS OWN top 3
    assert [r[0] for r in b[0]] == [0, 1, 2]                    # descending score
    assert st["n_truncated_by_cap"] == 14 and st["n_written"] == 6
    ties, _ = independent_class_candidates(np.zeros((6, 1)) + 1.0, boxes[:6], (100, 100), 0.01, 2)
    assert ties.query_index.tolist() == [0, 1]                  # ties broken by query index


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 80, 1000])
@pytest.mark.parametrize("cap", [None, 5])
def test_chunking_gives_identical_results(chunk, cap):
    rng = np.random.default_rng(3)
    q, n_c = 120, 17
    lg = rng.normal(-3, 2.5, (q, n_c))
    bx = np.column_stack([rng.uniform(0, 1, q), rng.uniform(0, 1, q), rng.uniform(0, .3, q), rng.uniform(0, .3, q)])
    ref, rst = independent_class_candidates(lg, bx, (640, 427), 0.02, cap)
    got, gst = independent_class_candidates(lg, bx, (640, 427), 0.02, cap, class_chunk_size=chunk)
    assert rst == gst and len(ref) > 0
    for f in ("query_index", "class_index", "score", "xyxy"):
        np.testing.assert_array_equal(getattr(ref, f), getattr(got, f))


def test_shapes_batch_and_argument_validation():
    lg3, bx3 = np.zeros((1, 4, 2)), np.full((1, 4, 4), .5)
    c, _ = independent_class_candidates(lg3, bx3, (100, 100), 0.1)
    assert len(c) == 8
    with pytest.raises(RuntimeError, match="batch size 1"):
        independent_class_candidates(np.zeros((2, 4, 2)), bx3, (100, 100), 0.1)
    with pytest.raises(RuntimeError, match="unexpected output shapes"):
        independent_class_candidates(np.zeros((3, 2)), np.full((4, 4), .5), (100, 100), 0.1)
    with pytest.raises(RuntimeError, match="unexpected output shapes"):
        independent_class_candidates(np.zeros((4, 2)), np.full((4, 3), .5), (100, 100), 0.1)
    for kw in ({"score_threshold": 1.5}, {"top_k_per_category": 0}, {"top_k_per_category": True},
               {"class_chunk_size": 0}, {"class_chunk_size": 2.5}):
        args = dict(logits=lg3, pred_boxes=bx3, image_size=(100, 100), score_threshold=0.1)
        args.update(kw)
        with pytest.raises(ConfigError):
            independent_class_candidates(**args)


def test_to_numpy_accepts_tensor_like_objects():
    class FakeTensor:
        def __init__(self, a):
            self.a = a

        def detach(self):
            return self

        def cpu(self):
            return self

        def float(self):
            return self

        def numpy(self):
            return self.a

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self.a, dtype=dtype)

    np.testing.assert_array_equal(to_numpy(FakeTensor(np.arange(3, dtype=np.float32))), [0, 1, 2])
    assert to_numpy([[1, 2]]).dtype == np.float64


def test_realistic_size_is_fast():
    rng = np.random.default_rng(0)
    lg = rng.normal(-6, 2, (3600, 80)).astype(np.float32)        # OWLv2-base: 60x60 queries, 80 COCO classes
    bx = np.column_stack([rng.uniform(.05, .95, 3600), rng.uniform(.05, .95, 3600),
                          rng.uniform(.01, .2, 3600), rng.uniform(.01, .2, 3600)]).astype(np.float32)
    t = time.perf_counter()
    c, st = independent_class_candidates(lg, bx, (640, 480), 0.01)
    assert time.perf_counter() - t < 10.0
    assert st["n_query_class_pairs"] == 3600 * 80 and len(c) == st["n_written"]


# ------------- agreement with an HF EMULATION (numpy; not real HF code) ---- #
def _hf_emulation(outputs, threshold, target_sizes):
    res = []
    for b, (h, w) in enumerate(target_sizes):
        probs = expit(np.asarray(outputs.logits[b], dtype=float))
        cx, cy, bw, bh = np.asarray(outputs.pred_boxes[b], dtype=float).reshape(-1, 4).T
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1) * max(h, w)
        keep = probs.max(1) > threshold
        res.append({"scores": probs.max(1)[keep], "labels": probs.argmax(1)[keep], "boxes": boxes[keep]})
    return res


def _hf_legacy(outputs, threshold, target_sizes):
    res = []
    for b, (h, w) in enumerate(target_sizes):
        probs = expit(np.asarray(outputs.logits[b], dtype=float))
        cx, cy, bw, bh = np.asarray(outputs.pred_boxes[b], dtype=float).reshape(-1, 4).T
        boxes = np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], axis=1)
        res.append({"scores": probs.max(1), "labels": probs.argmax(1), "boxes": boxes})
    return res


def test_independent_matches_hf_reference_for_single_class_and_guard_detects_mismatch():
    make = lambda lg, bx: SimpleNamespace(logits=np.array(lg), pred_boxes=np.array(bx))  # noqa: E731
    verify_independent_matches_reference(_hf_emulation, make)
    with pytest.raises(RuntimeError, match="disagrees with HF"):
        verify_independent_matches_reference(_hf_legacy, make)


# ------------------------------------- run_inference in independent mode ----- #
SIZES = {1: (640, 480), 2: (480, 640), 3: (500, 500)}


class TextLogitModel:
    """Mock model: logits[:, j] is a deterministic function of the TEXT of class j only
    (like OWLv2, where each text is embedded independently); boxes depend on the image only."""

    def __init__(self, override=None):
        self.override = override or {}

    def column(self, text, n_q):
        if text in self.override:
            return self.override[text]
        return np.random.default_rng(zlib.crc32(text.encode())).normal(-1.0, 2.0, n_q)

    def __call__(self, texts, image):
        w, h = image.size
        side = max(w, h)
        n_q = 60
        rng = np.random.default_rng(image.image_id)
        bw, bh = rng.uniform(20, 80, n_q), rng.uniform(20, 80, n_q)
        x, y = rng.uniform(0, w - 80, n_q), rng.uniform(0, h - 80, n_q)
        boxes = np.column_stack([(x + bw / 2) / side, (y + bh / 2) / side, bw / side, bh / side])
        logits = np.column_stack([self.column(t, n_q) for t in texts])
        return SimpleNamespace(logits=[logits], pred_boxes=[boxes])


@pytest.fixture
def env(tmp_path):
    gt = {"images": [{"id": i, "width": w, "height": h, "file_name": f"img{i}.jpg"} for i, (w, h) in SIZES.items()],
          "categories": [{"id": 3, "name": "car"}, {"id": 7, "name": "cat"}, {"id": 1, "name": "dog"}],
          "annotations": []}
    base = {"1": "a photo of a dog", "3": "a photo of a car", "7": "a photo of a cat"}
    prompts = {"prompt_sets": [
        {"id": "base", "category_prompts": base},
        {"id": "alt_car", "category_prompts": {**base, "3": "a photo of an automobile"}}]}
    contrasts = {"contrasts": [{
        "contrast_id": "car__automobile", "canonical_prompt_set": "base", "alternate_prompt_set": "alt_car",
        "target_category_id": 3, "canonical_expression": "a car", "alternate_expression": "an automobile",
        "template": "a photo of {expression}", "relation": "synonym", "justification": "dictionary synonyms"}]}
    for name, obj in (("gt", gt), ("prompts", prompts), ("contrasts", contrasts)):
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    (tmp_path / "images").mkdir()
    for i in SIZES:
        (tmp_path / "images" / f"img{i}.jpg").write_bytes(b"")

    def loader(path):
        i = int(path.stem[3:])
        return MockImage(path.name, *SIZES[i], image_id=i)

    return SimpleNamespace(root=tmp_path, gt=str(tmp_path / "gt.json"), prompts=str(tmp_path / "prompts.json"),
                           contrasts=str(tmp_path / "contrasts.json"), img_dir=str(tmp_path / "images"),
                           out=str(tmp_path / "dets.json"), loader=loader)


def _infer(env, model=None, **kw):
    model = model or TextLogitModel()
    kw.setdefault("score_threshold", 0.05)
    kw.setdefault("top_k_per_category", None)
    path = run_inference(env.gt, env.prompts, env.img_dir, env.out, MockProcessor(),
                         lambda **k: model(k["texts"], k["image"]), inference_mode=MODE_INDEPENDENT,
                         image_loader=env.loader, **kw)
    return json.loads(path.read_text())


def _dets(out, prompt, cats):
    return sorted((d["image_id"], d["category_id"], d["query_index"], d["score"], tuple(d["bbox"]))
                  for d in out["detections"] if d["prompt_id"] == prompt and d["category_id"] in cats)


def test_changing_one_prompt_changes_only_that_category_end_to_end(env):
    out = _infer(env)
    assert _dets(out, "base", {1, 7}) == _dets(out, "alt_car", {1, 7})        # non-target: bit-identical
    assert len(_dets(out, "base", {1, 7})) > 0
    assert _dets(out, "base", {3}) != _dets(out, "alt_car", {3})              # target: changed
    # same image queries seen by both prompt sets: same boxes for the target category too
    qb = {(d[0], d[2]): d[4] for d in _dets(out, "base", {3})}
    qa = {(d[0], d[2]): d[4] for d in _dets(out, "alt_car", {3})}
    assert all(qb[k] == qa[k] for k in set(qb) & set(qa))


def test_override_text_logits_do_not_leak_to_other_classes(env):
    """Make the new car prompt extremely confident on every query: with HF max-over-classes this
    would steal the queries of dog/cat; with independent queries nothing else moves."""
    base = _infer(env)
    stolen = _infer(env, TextLogitModel({"a photo of an automobile": np.full(60, 12.0)}))
    assert _dets(stolen, "alt_car", {1, 7}) == _dets(base, "alt_car", {1, 7})
    assert len(_dets(stolen, "alt_car", {3})) > len(_dets(base, "alt_car", {3}))


def test_same_query_same_box_across_classes_in_output(env):
    out = _infer(env, TextLogitModel({"a photo of a dog": np.full(60, 3.0), "a photo of a cat": np.full(60, 3.0)}))
    per_q = {}
    for d in out["detections"]:
        if d["prompt_id"] == "base" and d["image_id"] == 1 and d["category_id"] in (1, 7):
            per_q.setdefault(d["query_index"], {})[d["category_id"]] = d["bbox"]
    shared = [v for v in per_q.values() if len(v) == 2]
    assert len(shared) == 60 and all(v[1] == v[7] for v in shared)


def test_meta_provenance_and_filter_stats(env):
    out = _infer(env, class_chunk_size=2, max_images=2, seed=5, contrasts=env.contrasts)
    m = out["meta"]
    assert m["inference_mode"] == "independent_class_queries" and "no max over classes" in m["inference_mode_description"]
    assert m["category_order"] == [1, 3, 7] and m["class_chunk_size"] == 2
    assert m["prompt_ids"] == ["base", "alt_car"] and len(m["image_ids"]) == 2 and m["sampling_seed"] == 5
    assert m["prompt_texts"]["base"] == {"1": "a photo of a dog", "3": "a photo of a car", "7": "a photo of a cat"}
    assert m["contrast_manifest"]["contrast_ids"] == ["car__automobile"] and len(m["contrast_manifest"]["sha256"]) == 64
    assert m["score_threshold"] == 0.05 and m["cap_policy"] == "none"
    for pid in m["prompt_ids"]:
        st = m["filter_stats"][pid]
        assert set(st) == set(INDEP_FILTER_KEYS) and st["n_queries"] == 120 and st["n_query_class_pairs"] == 360
        assert st["n_written"] == sum(d["prompt_id"] == pid for d in out["detections"])
        assert st["n_candidates"] + st["n_below_threshold"] == st["n_query_class_pairs"]
    # same image ids and class order for all prompt sets: one list, one order
    assert len({d["image_id"] for d in out["detections"]}) <= 2


def test_chunking_and_cap_through_run_inference(env):
    a = _infer(env)
    b = _infer(env, class_chunk_size=1)
    assert a["detections"] == b["detections"]
    capped = _infer(env, top_k_per_category=4)
    for pid in ("base", "alt_car"):
        counts = {}
        for d in capped["detections"]:
            if d["prompt_id"] == pid:
                counts[(d["image_id"], d["category_id"])] = counts.get((d["image_id"], d["category_id"]), 0) + 1
        assert max(counts.values()) <= 4
        assert capped["meta"]["filter_stats"][pid]["n_truncated_by_cap"] > 0
    assert capped["meta"]["cap_policy"] == "per_image_per_category"


@pytest.mark.parametrize("iid", [1, 2, 3])
def test_boxes_in_original_pixels_landscape_portrait_square(env, iid):
    out = _infer(env)
    w, h = SIZES[iid]
    boxes = [d["bbox"] for d in out["detections"] if d["image_id"] == iid]
    assert boxes
    for x, y, bw, bh in boxes:   # TextLogitModel places every box inside the original image
        assert -1e-6 <= x and -1e-6 <= y and x + bw <= w + 1e-6 and y + bh <= h + 1e-6


def test_output_loads_in_pipeline_and_keeps_query_index(env):
    _infer(env)
    gt = load_ground_truth(env.gt)
    d = load_detections(env.out, gt, load_prompt_sets(env.prompts, gt.categories))
    assert (d.table.query_index >= 0).all() and len(d.table) > 0


def test_no_hf_postprocess_needed_in_independent_mode(env):
    # MockProcessor has no image_processor: independent mode must not touch HF post-processing.
    assert not hasattr(MockProcessor(), "image_processor")
    _infer(env)


def test_contrast_manifest_checked_before_any_model_call(env):
    calls = []
    prompts = json.loads(open(env.prompts).read())
    prompts["prompt_sets"][1]["category_prompts"]["1"] = "a photo of a puppy"      # second category changed
    open(env.prompts, "w").write(json.dumps(prompts))
    with pytest.raises(ValidationError, match="differ for non-target"):
        run_inference(env.gt, env.prompts, env.img_dir, env.out, MockProcessor(),
                      lambda **k: calls.append(1), inference_mode=MODE_INDEPENDENT,
                      contrasts=env.contrasts, image_loader=env.loader)
    assert calls == []


def test_prompt_sets_must_match_contrasts(env):
    with pytest.raises(ValidationError, match="do not match the contrast manifest"):
        _infer(env, prompt_ids=["base"], contrasts=env.contrasts)


def test_missing_mode_refused(env):
    with pytest.raises(ConfigError, match="no default"):
        run_inference(env.gt, env.prompts, env.img_dir, env.out, MockProcessor(), lambda **k: None,
                      inference_mode=None, image_loader=env.loader)
    with pytest.raises(ConfigError):
        _infer(env, class_chunk_size=0)


def test_invalid_image_path_and_empty_outputs(env):
    import os
    class Empty:
        def __call__(self, texts, image):
            return SimpleNamespace(logits=[np.zeros((0, len(texts)))], pred_boxes=[np.zeros((0, 4))])

    out = _infer(env, Empty())
    assert out["detections"] == [] and out["meta"]["image_ids"] == [1, 2, 3]
    os.remove(env.root / "images" / "img2.jpg")
    with pytest.raises(ValidationError, match="not found"):
        _infer(env)
