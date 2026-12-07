import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def gt_dict():
    """Two images, two categories, one crowd region."""
    return {
        "images": [{"id": 1, "width": 100, "height": 100}, {"id": 2, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "dog"}, {"id": 2, "name": "cat"}],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0},
            {"id": 11, "image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "iscrowd": 0},
            {"id": 12, "image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10], "iscrowd": 0},
            {"id": 13, "image_id": 2, "category_id": 1, "bbox": [20, 20, 40, 40], "iscrowd": 1},
        ],
    }


@pytest.fixture
def prompts_dict():
    return {"prompt_sets": [
        {"id": "a", "category_prompts": {"1": "dog", "2": "cat"}},
        {"id": "b", "category_prompts": {"1": "puppy", "2": "kitten"}},
    ]}


@pytest.fixture
def dets_dict():
    return {
        "meta": {"image_ids": [1, 2], "prompt_ids": ["a", "b"]},
        "detections": [
            {"image_id": 1, "prompt_id": "a", "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
            {"image_id": 1, "prompt_id": "a", "category_id": 1, "bbox": [1, 0, 10, 10], "score": 0.8},
            {"image_id": 1, "prompt_id": "a", "category_id": 2, "bbox": [80, 80, 5, 5], "score": 0.3},
            {"image_id": 2, "prompt_id": "a", "category_id": 1, "bbox": [25, 25, 10, 10], "score": 0.5},
            {"image_id": 1, "prompt_id": "b", "category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.7},
        ],
    }


@pytest.fixture
def parsed(gt_dict, prompts_dict, dets_dict):
    from ovd_calib.io import parse_detections, parse_ground_truth, parse_prompt_sets

    gt = parse_ground_truth(gt_dict)
    ps = parse_prompt_sets(prompts_dict, gt.categories)
    d = parse_detections(dets_dict, gt, ps)
    return gt, ps, d


@pytest.fixture
def deepcopy():
    return copy.deepcopy
