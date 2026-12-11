"""Matching under class-conditional candidates, provenance checks, and the synthetic
independent-mode end-to-end run."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ovd_calib.config import load_config
from ovd_calib.errors import ConfigError, ValidationError
from ovd_calib.io import parse_detections, parse_ground_truth, parse_prompt_sets
from ovd_calib.matching import STATUS_FP, STATUS_TP, match_detections, match_group
from ovd_calib.provenance import check_provenance

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------- matching ----- #
@pytest.fixture
def two_class():
    gt = parse_ground_truth({
        "images": [{"id": 1}],
        "categories": [{"id": 1, "name": "dog"}, {"id": 2, "name": "cat"}],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                        {"id": 11, "image_id": 1, "category_id": 2, "bbox": [50, 50, 10, 10]}]})
    ps = parse_prompt_sets({"prompt_sets": [{"id": "p", "category_prompts": {"1": "dog", "2": "cat"}}]},
                           gt.categories)
    return gt, ps


def test_candidate_of_class_a_cannot_match_or_consume_gt_of_class_b(two_class):
    gt, ps = two_class
    # The SAME query box (query 5) is a candidate for both classes, over the dog GT.
    dets = {"meta": {"image_ids": [1], "prompt_ids": ["p"]}, "detections": [
        {"image_id": 1, "prompt_id": "p", "category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.99, "query_index": 5},
        {"image_id": 1, "prompt_id": "p", "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.40, "query_index": 5},
    ]}
    m = match_detections(gt, parse_detections(dets, gt, ps)).detections.set_index("det_id")
    assert m.loc[0, "status"] == STATUS_FP and m.loc[0, "matched_ann_id"] == -1   # cat candidate on a dog: FP
    assert m.loc[1, "status"] == STATUS_TP and m.loc[1, "matched_ann_id"] == 10   # dog GT not consumed by it
    assert list(m.query_index) == [5, 5]


def test_matching_is_independent_per_class_even_with_higher_scores_elsewhere(two_class):
    gt, ps = two_class
    base = [{"image_id": 1, "prompt_id": "p", "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.5}]
    extra = [{"image_id": 1, "prompt_id": "p", "category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.99}]
    meta = {"image_ids": [1], "prompt_ids": ["p"]}
    a = match_detections(gt, parse_detections({"meta": meta, "detections": base}, gt, ps)).detections
    b = match_detections(gt, parse_detections({"meta": meta, "detections": base + extra}, gt, ps)).detections
    da, db = a[a.category_id == 1].iloc[0], b[b.category_id == 1].iloc[0]
    assert (da.status, da.matched_ann_id, da.label) == (db.status, db.matched_ann_id, db.label)


def test_empty_gt_fast_path_equals_general_path():
    boxes = np.array([[0, 0, 10, 10], [5, 5, 10, 10], [30, 30, 4, 4]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    fast = match_group(boxes, scores, np.zeros((0, 4)), np.zeros(0, bool), 0.5)
    general = match_group(boxes, scores, np.array([[500.0, 500, 5, 5]]), np.array([False]), 0.5)  # far GT
    for f, g in zip(fast, general):
        np.testing.assert_array_equal(f, g)
    assert list(fast[0]) == [STATUS_FP] * 3 and list(fast[1]) == [-1] * 3 and not fast[2].any()


# ----------------------------------------------------------- provenance ----- #
def _setup():
    gt = parse_ground_truth({"images": [{"id": 1}], "categories": [{"id": 1, "name": "a"}, {"id": 3, "name": "b"}],
                             "annotations": []})
    ps = parse_prompt_sets({"prompt_sets": [{"id": "p", "category_prompts": {"1": "x", "3": "y"}},
                                            {"id": "q", "category_prompts": {"1": "x", "3": "z"}}]}, gt.categories)
    keys = ["n_queries", "n_query_class_pairs", "n_below_threshold", "n_candidates", "n_dropped_degenerate",
            "n_dropped_outside_image", "n_kept_partially_outside", "n_truncated_by_cap", "n_written"]
    meta = {"inference_mode": "independent_class_queries", "synthetic": False, "model_name": "m",
            "processor_name": "m", "transformers_version": "1", "torch_version": "2", "sampling_seed": 0,
            "score_threshold": 0.01, "cap_policy": "none", "category_order": [1, 3],
            "prompt_texts": {"p": {"1": "x", "3": "y"}, "q": {"1": "x", "3": "z"}},
            "filter_stats": {p: dict.fromkeys(keys, 0) for p in ("p", "q")}}
    return gt, ps, meta


def test_provenance_accepts_complete_meta():
    gt, ps, meta = _setup()
    check_provenance(meta, gt, ps, ["p", "q"], expected_mode="independent_class_queries")


@pytest.mark.parametrize("mutate, msg", [
    (lambda m: m.pop("inference_mode"), "inference_mode must be one of"),
    (lambda m: m.update(inference_mode="max"), "inference_mode must be one of"),
    (lambda m: m.update(inference_mode="max_class_postprocess"), "requires"),
    (lambda m: m["category_order"].reverse(), "category_order"),
    (lambda m: m["prompt_texts"]["q"].update({"3": "other"}), r"differ from the prompts file for category id\(s\) \['3'\]"),
    (lambda m: m.pop("prompt_texts"), "prompt_texts missing"),
    (lambda m: m.pop("transformers_version"), "provenance field"),
    (lambda m: m["filter_stats"]["p"].pop("n_written"), "combine outputs of different inference modes"),
    (lambda m: m["filter_stats"].update(q={"n_raw_boxes": 0}), "combine outputs of different inference modes"),
    (lambda m: m.pop("filter_stats"), "filter_stats missing"),
])
def test_provenance_rejections(mutate, msg):
    gt, ps, meta = _setup()
    mutate(meta)
    with pytest.raises(ValidationError, match=msg):
        check_provenance(meta, gt, ps, ["p", "q"], expected_mode="independent_class_queries")


def test_synthetic_generator_mode_requires_synthetic_flag():
    gt, ps, meta = _setup()
    meta.update(inference_mode="synthetic_generator", synthetic=False)
    with pytest.raises(ValidationError, match="requires meta.synthetic"):
        check_provenance(meta, gt, ps, ["p", "q"])


def test_old_style_detections_without_mode_are_refused_by_pipeline(tmp_path):
    from ovd_calib.pipeline import run

    src = ROOT / "data" / "synthetic"
    det = json.loads((src / "detections.json").read_text())
    del det["meta"]["inference_mode"]
    (tmp_path / "det.json").write_text(json.dumps(det))
    cfg = _cfg(tmp_path, {"data": {"detections": str(tmp_path / "det.json")}})
    with pytest.raises(ValidationError, match="never be mixed silently|cannot be attributed"):
        run(cfg)


def test_expected_mode_mismatch_refused_by_pipeline(tmp_path):
    from ovd_calib.pipeline import run

    with pytest.raises(ValidationError, match="requires 'independent_class_queries'"):
        run(_cfg(tmp_path, {"experiment": {"inference_mode": "independent_class_queries"}}))


def test_config_rejects_unknown_inference_mode():
    raw = yaml.safe_load((ROOT / "configs" / "synthetic.yaml").read_text())
    raw["experiment"]["inference_mode"] = "nms"
    from ovd_calib.config import parse_config
    with pytest.raises(ConfigError, match="experiment.inference_mode"):
        parse_config(raw)


# ------------------------------- synthetic independent end-to-end -------------- #
def _cfg(tmp_path, overrides=None, base="synthetic.yaml", data_dir="synthetic"):
    raw = yaml.safe_load((ROOT / "configs" / base).read_text())
    for k in ("ground_truth", "prompts", "detections", "contrasts"):
        raw["data"][k] = str(ROOT / "data" / data_dir / f"{k}.json")
    raw["output_dir"] = str(tmp_path / "out")
    raw["bootstrap"]["n_replicates"] = 10
    for k, v in (overrides or {}).items():
        raw.setdefault(k, {}).update(v)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    return load_config(p)


def test_committed_independent_synthetic_data_is_valid_and_invariant():
    d = json.loads((ROOT / "data/synthetic_independent/detections.json").read_text())
    m = d["meta"]
    assert m["inference_mode"] == "independent_class_queries" and m["synthetic"] is True and m["mock_model"] is True
    assert "NOT OWLv2" in m["detector"]
    key = lambda x: (x["image_id"], x["category_id"], x["query_index"], x["score"], tuple(x["bbox"]))  # noqa: E731
    by = {}
    for x in d["detections"]:
        by.setdefault(x["prompt_id"], []).append(x)
    # alt_car changes category 3 only: all other categories are bit-identical to base.
    non_target = lambda lst: sorted(key(x) for x in lst if x["category_id"] != 3)  # noqa: E731
    assert non_target(by["base"]) == non_target(by["alt_car"]) and len(non_target(by["base"])) > 1000
    assert sorted(key(x) for x in by["base"] if x["category_id"] == 3) != \
        sorted(key(x) for x in by["alt_car"] if x["category_id"] == 3)
    # the same query yields candidates for several classes
    per_q = {}
    for x in by["base"]:
        per_q.setdefault((x["image_id"], x["query_index"]), set()).add(x["category_id"])
    assert max(len(v) for v in per_q.values()) > 1


def test_regenerating_independent_synthetic_is_deterministic(tmp_path):
    from ovd_calib.synthetic_raw import write

    write(tmp_path / "a", n_images=30, seed=3)
    write(tmp_path / "b", n_images=30, seed=3)
    da = json.loads((tmp_path / "a" / "detections.json").read_text())
    db = json.loads((tmp_path / "b" / "detections.json").read_text())
    assert da["detections"] == db["detections"] and len(da["detections"]) > 0


def test_independent_synthetic_pipeline_end_to_end(tmp_path):
    from ovd_calib.pipeline import run

    cfg = _cfg(tmp_path, base="synthetic_independent.yaml", data_dir="synthetic_independent")
    res = run(cfg)
    out = tmp_path / "out"
    man = json.loads((out / "run_manifest.json").read_text())
    assert man["inference_mode"] == "independent_class_queries"
    assert man["filtering"]["inference_time_meta"]["filter_stats"]["base"]["n_query_class_pairs"] > 0
    assert man["filtering"]["inference_time_meta"]["score_threshold"] == 0.05
    text = (out / "summary.md").read_text()
    assert "SYNTHETIC DATA" in text and "Class-conditional proposal scoring" in text and "NOT standard OWLv2" in text
    assert "proposal-level" in text and "not** LaECE" in text
    assert set(res.metrics.contrast_id) == {"car__automobile", "bicycle__push_bike"}
    # spill-over check: non-target categories are identical across the two prompt sets by construction
    sp = res.detection[res.detection.category_scope == "non_target_spillover_check"]
    for _, g in sp.groupby("contrast_id"):
        assert g["map"].nunique() == 1 and g.n_detections.nunique() == 1
    md = pd.read_csv(out / "matched_detections.csv")
    assert (md.query_index >= 0).all() and {"tp", "fp"} <= set(md.status)
    # matching never lets a candidate consume another class's GT
    gt = json.loads((ROOT / "data/synthetic_independent/ground_truth.json").read_text())
    ann_cat = {a["id"]: a["category_id"] for a in gt["annotations"]}
    tp = md[md.status == "tp"]
    assert (tp.matched_ann_id.map(ann_cat) == tp.category_id).all()
