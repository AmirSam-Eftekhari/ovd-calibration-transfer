import pytest

from ovd_calib.errors import ConfigError
from ovd_calib.sampling import sample_image_ids

IDS = list(range(1, 501))


def test_same_seed_same_sample_independent_of_input_order():
    a = sample_image_ids(IDS, 20, seed=3)
    b = sample_image_ids(list(reversed(IDS)), 20, seed=3)
    assert a == b


def test_different_seeds_can_differ():
    samples = {tuple(sample_image_ids(IDS, 20, seed=s)) for s in range(5)}
    assert len(samples) > 1


def test_size_respected_sorted_unique_subset():
    s = sample_image_ids(IDS, 37, seed=0)
    assert len(s) == 37 == len(set(s))
    assert s == sorted(s) and set(s) <= set(IDS)
    assert s != IDS[:37]  # not simply the first sorted ids


def test_none_returns_all_sorted():
    assert sample_image_ids([3, 1, 2], None, seed=0) == [1, 2, 3]
    assert sample_image_ids(IDS, len(IDS), seed=0) == IDS


@pytest.mark.parametrize("n, msg", [(0, ">= 1"), (-5, ">= 1"), (501, "exceeds"), (2.5, "positive integer"),
                                    ("10", "positive integer"), (True, "positive integer")])
def test_invalid_sizes(n, msg):
    with pytest.raises(ConfigError, match=msg):
        sample_image_ids(IDS, n, seed=0)


def test_invalid_seed_and_empty():
    with pytest.raises(ConfigError, match="seed"):
        sample_image_ids(IDS, 5, seed=-1)
    with pytest.raises(ConfigError, match="empty"):
        sample_image_ids([], 1, seed=0)


# ------------------------- COCO prompt/contrast builder ------------------------- #
def test_coco_prompt_builder_isolates_each_contrast():
    from ovd_calib.coco_prompts import build, with_article

    coco = {"categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}, {"id": 62, "name": "tv"},
                           {"id": 77, "name": "cell phone"}]}
    spec = {"contrasts": [
        {"category": "car", "alternate": "automobile", "relation": "synonym", "justification": "j"},
        {"category": "tv", "alternate": "television", "relation": "synonym", "justification": "j"}]}
    out = build(coco, spec)
    sets = {s["id"]: s["category_prompts"] for s in out["prompts.json"]["prompt_sets"]}
    assert sets["base"]["3"] == "a photo of a car" and sets["base"]["1"] == "a photo of a person"
    assert sets["alt_car"]["3"] == "a photo of an automobile"
    for sid, cid in (("alt_car", "3"), ("alt_tv", "62")):
        assert [k for k in sets["base"] if sets["base"][k] != sets[sid][k]] == [cid]
    assert with_article("an apple") == "an apple" and with_article("umbrella") == "an umbrella"
    assert [c["contrast_id"] for c in out["contrasts.json"]["contrasts"]] == ["car__automobile", "tv__television"]


@pytest.mark.parametrize("spec, msg", [
    ({"contrasts": []}, "non-empty"),
    ({"contrasts": [{"category": "dragon", "alternate": "x", "relation": "synonym", "justification": "j"}]},
     "not a COCO category"),
    ({"contrasts": [{"category": "car", "alternate": "x"}]}, "missing field"),
    ({"contrasts": [{"category": "car", "alternate": "car", "relation": "synonym", "justification": "j"}]},
     "identical|do not differ"),
])
def test_coco_prompt_builder_errors(spec, msg):
    from ovd_calib.coco_prompts import build
    from ovd_calib.errors import ValidationError

    with pytest.raises(ValidationError, match=msg):
        build({"categories": [{"id": 3, "name": "car"}]}, spec)
