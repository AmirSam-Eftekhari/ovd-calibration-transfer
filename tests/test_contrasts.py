import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ovd_calib.config import load_config
from ovd_calib.contrasts import parse_contrasts
from ovd_calib.errors import ConfigError, ValidationError
from ovd_calib.io import parse_ground_truth, parse_prompt_sets

ROOT = Path(__file__).resolve().parents[1]
CATS = {1: "dog", 2: "cat", 3: "car"}


def _ps(**over):
    base = {"1": "a photo of a dog", "2": "a photo of a cat", "3": "a photo of a car"}
    sets = [{"id": "base", "category_prompts": base}]
    for pid, cp in over.items():
        sets.append({"id": pid, "category_prompts": {**base, **cp}})
    return parse_prompt_sets({"prompt_sets": sets}, CATS)


def _contrast(**over):
    c = {"contrast_id": "car__automobile", "canonical_prompt_set": "base", "alternate_prompt_set": "alt",
         "target_category_id": 3, "canonical_expression": "a car", "alternate_expression": "an automobile",
         "template": "a photo of {expression}", "relation": "synonym",
         "justification": "standard dictionary synonyms"}
    c.update(over)
    return c


def test_valid_contrast():
    ps = _ps(alt={"3": "a photo of an automobile"})
    (c,) = parse_contrasts({"contrasts": [_contrast()]}, ps, CATS)
    assert c.target_category_id == 3 and c.render(c.alternate_expression) == "a photo of an automobile"


def test_rejects_multiple_changed_categories():
    ps = _ps(alt={"3": "a photo of an automobile", "1": "a photo of a puppy"})
    with pytest.raises(ValidationError, match=r"also differ for non-target category id\(s\) \[1\]"):
        parse_contrasts({"contrasts": [_contrast()]}, ps, CATS)


def test_rejects_all_categories_changed():
    ps = _ps(alt={"1": "a photo of a puppy", "2": "a photo of a kitten", "3": "a photo of an automobile"})
    with pytest.raises(ValidationError, match=r"\[1, 2\]"):
        parse_contrasts({"contrasts": [_contrast()]}, ps, CATS)


def test_rejects_when_target_unchanged():
    ps = _ps(alt={"1": "a photo of a puppy"})
    with pytest.raises(ValidationError, match="do not differ for the target"):
        parse_contrasts({"contrasts": [_contrast()]}, ps, CATS)


def test_rejects_different_templates():
    ps = _ps(alt={"3": "an image of an automobile"})
    with pytest.raises(ValidationError, match="expected 'a photo of an automobile'"):
        parse_contrasts({"contrasts": [_contrast()]}, ps, CATS)


def test_rejects_declared_expression_not_matching_prompt():
    ps = _ps(alt={"3": "a photo of an automobile"})
    with pytest.raises(ValidationError, match="canonical prompt"):
        parse_contrasts({"contrasts": [_contrast(canonical_expression="a vehicle")]}, ps, CATS)


@pytest.mark.parametrize("over, msg", [
    ({"template": "a photo of a car"}, "exactly once"),
    ({"template": "{expression} {expression}"}, "exactly once"),
    ({"alternate_expression": "A Car"}, "identical"),
    ({"alternate_prompt_set": "nope"}, "not a defined prompt set"),
    ({"alternate_prompt_set": "base"}, "are the same"),
    ({"target_category_id": 9}, "not a ground-truth category"),
    ({"target_category_id": "3"}, "not a ground-truth category"),
    ({"relation": "synonymous"}, "relation"),
    ({"justification": "  "}, "justification must be a non-empty string"),
    ({"extra": 1}, "unknown field"),
    ({"contrast_id": ""}, "contrast_id must be a non-empty string"),
])
def test_field_validation(over, msg):
    ps = _ps(alt={"3": "a photo of an automobile"})
    with pytest.raises(ValidationError, match=msg):
        parse_contrasts({"contrasts": [_contrast(**over)]}, ps, CATS)


def test_missing_field_and_duplicates():
    ps = _ps(alt={"3": "a photo of an automobile"})
    c = _contrast()
    del c["target_category_id"]
    with pytest.raises(ValidationError, match="missing field"):
        parse_contrasts({"contrasts": [c]}, ps, CATS)
    with pytest.raises(ValidationError, match="duplicate contrast_id"):
        parse_contrasts({"contrasts": [_contrast(), _contrast()]}, ps, CATS)
    with pytest.raises(ValidationError, match="already uses prompt sets"):
        parse_contrasts({"contrasts": [_contrast(), _contrast(contrast_id="x")]}, ps, CATS)
    with pytest.raises(ValidationError, match="empty"):
        parse_contrasts({"contrasts": []}, ps, CATS)


def test_synthetic_contrasts_validate():
    gt = parse_ground_truth(json.loads((ROOT / "data/synthetic/ground_truth.json").read_text()))
    ps = parse_prompt_sets(json.loads((ROOT / "data/synthetic/prompts.json").read_text()), gt.categories)
    cs = parse_contrasts(json.loads((ROOT / "data/synthetic/contrasts.json").read_text()), ps, gt.categories)
    assert {c.relation for c in cs} == {"synonym", "hyponym"}


# --------------------------- contrast-mode pipeline --------------------------- #
def _cfg(tmp_path, **sections):
    raw = yaml.safe_load((ROOT / "configs" / "synthetic.yaml").read_text())
    for k in ("ground_truth", "prompts", "detections", "contrasts"):
        raw["data"][k] = str(ROOT / "data" / "synthetic" / f"{k}.json")
    raw["output_dir"] = str(tmp_path / "out")
    raw["bootstrap"]["n_replicates"] = 10
    for k, v in sections.items():
        raw.setdefault(k, {}).update(v)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    return load_config(p)


def test_contrast_pipeline_uses_target_category_only_and_records_exclusions(tmp_path):
    from ovd_calib.pipeline import run

    res = run(_cfg(tmp_path))
    assert set(res.metrics.contrast_id) == {"car__automobile", "bicycle__push_bike"}  # dog__puppy excluded
    man = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert [c["contrast_id"] for c in man["contrasts"]["excluded_by_relation"]] == ["dog__puppy"]
    assert man["experiment_mode"] == "contrasts"
    assert man["filtering"]["evaluation_time"]["cap_policy"] == "none"
    # both directions, two prompt sets per contrast
    for cid, g in res.metrics.groupby("contrast_id"):
        assert g.target_prompt.nunique() == 2
    # population counts only target-category detections
    md = pd.read_csv(tmp_path / "out" / "matched_detections.csv")
    pop = res.population[(res.population.contrast_id == "car__automobile") & (res.population.prompt_id == "base")]
    split = json.loads((tmp_path / "out" / "split.json").read_text())
    n_cal = len(md[(md.prompt_id == "base") & (md.category_id == 3) & md.in_calibration
                   & md.image_id.isin(split["calibration"])])
    assert pop[pop.split == "calibration"].n_detections.item() == n_cal
    # spill-over rows exist for non-target categories; identical by construction in synthetic data
    sp = res.detection[res.detection.category_scope == "non_target_spillover_check"]
    assert len(sp) == 4
    for cid, g in sp.groupby("contrast_id"):
        assert g["map"].nunique() == 1 and g.n_detections.nunique() == 1
    assert set(res.metrics.analysis_role) == {"baseline", "primary", "secondary"}


def test_include_hyponym_explicitly(tmp_path):
    from ovd_calib.pipeline import run

    res = run(_cfg(tmp_path, experiment={"include_relations": ["synonym", "hyponym"]}))
    assert "dog__puppy" in set(res.metrics.contrast_id)


def test_no_included_contrast_is_an_error(tmp_path):
    from ovd_calib.pipeline import run

    with pytest.raises(ConfigError, match="no contrast has a relation"):
        run(_cfg(tmp_path, experiment={"include_relations": ["hypernym"]}))


def test_contrast_insufficient_data_skip_vs_error(tmp_path):
    from ovd_calib.errors import InsufficientCalibrationData
    from ovd_calib.pipeline import run

    res = run(_cfg(tmp_path, calibration={"min_positives": 10**6}))
    cal = res.metrics[res.metrics.condition != "uncalibrated"]
    assert (cal.status == "skipped_insufficient_data").all() and len(res.skipped) > 0
    assert all("contrast_id" in s for s in res.skipped)
    with pytest.raises(InsufficientCalibrationData):
        run(_cfg(tmp_path, calibration={"min_positives": 10**6, "on_insufficient": "error"}))


def test_prompt_sets_mode_still_available(tmp_path):
    from ovd_calib.pipeline import run

    res = run(_cfg(tmp_path, experiment={"mode": "prompt_sets"}, matching={"max_dets_per_image_category": 100}))
    assert "contrast_id" not in res.metrics.columns
    assert set(res.detection.category_scope) == {"all"}
