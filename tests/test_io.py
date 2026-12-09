import json

import pytest

from ovd_calib.errors import ValidationError
from ovd_calib.io import (
    load_ground_truth,
    parse_detections,
    parse_ground_truth,
    parse_prompt_sets,
    require_prompts,
)


def test_valid_inputs_parse(parsed):
    gt, ps, d = parsed
    assert list(gt.image_ids) == [1, 2]
    assert set(gt.categories) == {1, 2}
    assert len(gt.annotations) == 4
    assert set(ps) == {"a", "b"}
    assert len(d.table) == 5
    assert d.prompt_ids == ["a", "b"]


@pytest.mark.parametrize("mutate, msg", [
    (lambda g: g.pop("images"), "missing top-level key 'images'"),
    (lambda g: g["images"].append({"id": 1}), "duplicate image id 1"),
    (lambda g: g["images"].append({"id": "x"}), "id must be an integer"),
    (lambda g: g["categories"].append({"id": 1, "name": "x"}), "duplicate category id 1"),
    (lambda g: g["annotations"][0].update(bbox=[0, 0, 0, 5]), "width and height must be > 0"),
    (lambda g: g["annotations"][0].update(bbox=[0, 0, float("nan"), 5]), "non-finite"),
    (lambda g: g["annotations"][0].update(bbox=[0, 0, 5]), "list of 4 numbers"),
    (lambda g: g["annotations"][0].update(image_id=99), "not in images"),
    (lambda g: g["annotations"][0].update(category_id=99), "not in categories"),
    (lambda g: g["annotations"][0].update(iscrowd=2), "iscrowd must be 0 or 1"),
    (lambda g: g["annotations"][1].update(id=10), "duplicate annotation id 10"),
    (lambda g: g["annotations"][0].pop("bbox"), "missing field"),
])
def test_ground_truth_errors(gt_dict, mutate, msg):
    mutate(gt_dict)
    with pytest.raises(ValidationError, match=msg):
        parse_ground_truth(gt_dict)


def test_ground_truth_reports_all_errors(gt_dict):
    gt_dict["annotations"][0]["bbox"] = [0, 0, -1, 1]
    gt_dict["annotations"][1]["image_id"] = 99
    with pytest.raises(ValidationError) as e:
        parse_ground_truth(gt_dict)
    assert "2 validation error(s)" in str(e.value)


def test_load_missing_and_bad_json(tmp_path):
    with pytest.raises(ValidationError, match="File not found"):
        load_ground_truth(tmp_path / "nope.json")
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    with pytest.raises(ValidationError, match="Invalid JSON"):
        load_ground_truth(p)


def test_prompt_sets_require_full_coverage(gt_dict):
    gt = parse_ground_truth(gt_dict)
    with pytest.raises(ValidationError, match=r"no prompt for category id\(s\) \[2\]"):
        parse_prompt_sets({"prompt_sets": [{"id": "a", "category_prompts": {"1": "dog"}}]}, gt.categories)
    with pytest.raises(ValidationError, match="not in ground-truth categories"):
        parse_prompt_sets({"prompt_sets": [{"id": "a", "category_prompts": {"1": "d", "2": "c", "7": "x"}}]},
                          gt.categories)
    with pytest.raises(ValidationError, match="duplicate prompt set id"):
        ps = {"id": "a", "category_prompts": {"1": "d", "2": "c"}}
        parse_prompt_sets({"prompt_sets": [ps, ps]}, gt.categories)
    with pytest.raises(ValidationError, match="non-empty string"):
        parse_prompt_sets({"prompt_sets": [{"id": "a", "category_prompts": {"1": "", "2": "c"}}]}, gt.categories)


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d["detections"][0].update(score=1.5), r"score must be a finite number in \[0, 1\]"),
    (lambda d: d["detections"][0].update(score=float("nan")), "score must be a finite number"),
    (lambda d: d["detections"][0].update(score=True), "score must be a finite number"),
    (lambda d: d["detections"][0].update(image_id=3), "not listed in meta.image_ids"),
    (lambda d: d["detections"][0].update(image_id=[1]), "not listed in meta.image_ids"),
    (lambda d: d["detections"][0].update(prompt_id="zzz"), "not listed in meta.prompt_ids"),
    (lambda d: d["detections"][0].update(category_id=5), "not in ground-truth categories"),
    (lambda d: d["detections"][0].update(bbox=[0, 0, 1, -1]), "width and height must be > 0"),
    (lambda d: d["detections"][0].pop("score"), "missing field"),
    (lambda d: d["meta"].update(image_ids=[1, 99]), "image 99 not in ground truth"),
    (lambda d: d["meta"].update(image_ids=[1, 1]), "duplicate image 1"),
    (lambda d: d["meta"].update(prompt_ids=["a", "q"]), "prompt set 'q' not defined"),
    (lambda d: d["meta"].update(image_ids=[]), "meta.image_ids must be a non-empty list"),
    (lambda d: d.pop("meta"), "missing or invalid 'meta'"),
])
def test_detection_errors(gt_dict, prompts_dict, dets_dict, mutate, msg):
    gt = parse_ground_truth(gt_dict)
    ps = parse_prompt_sets(prompts_dict, gt.categories)
    mutate(dets_dict)
    with pytest.raises(ValidationError, match=msg):
        parse_detections(dets_dict, gt, ps)


def test_images_without_detections_are_kept(gt_dict, prompts_dict, dets_dict):
    gt = parse_ground_truth(gt_dict)
    ps = parse_prompt_sets(prompts_dict, gt.categories)
    dets_dict["detections"] = [x for x in dets_dict["detections"] if x["image_id"] == 1]
    d = parse_detections(dets_dict, gt, ps)
    assert list(d.image_ids) == [1, 2]  # image 2 run but had no detections


def test_require_prompts():
    require_prompts(["a", "b"], ["a"], "x")
    with pytest.raises(ValidationError, match=r"\['c'\]"):
        require_prompts(["a", "b"], ["a", "c"], "x")


def test_synthetic_files_validate():
    from pathlib import Path

    from ovd_calib.io import load_detections, load_prompt_sets

    root = Path(__file__).resolve().parents[1] / "data" / "synthetic"
    gt = load_ground_truth(root / "ground_truth.json")
    ps = load_prompt_sets(root / "prompts.json", gt.categories)
    d = load_detections(root / "detections.json", gt, ps)
    assert d.meta["synthetic"] is True
    assert len(d.table) > 1000
    assert json.loads((root / "prompts.json").read_text())["prompt_sets"]
