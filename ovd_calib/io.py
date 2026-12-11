"""Loading and strict validation of ground truth, prompt sets and detections.

File formats (all JSON) are documented in README.md ("Data formats").

Design rule: nothing is silently dropped or repaired. Every problem found is
collected and reported in a single :class:`ValidationError` (first
``MAX_REPORTED_ERRORS`` messages shown, with the total count).
"""

from __future__ import annotations

from collections.abc import Iterable

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

from .errors import ValidationError

MAX_REPORTED_ERRORS = 20


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class _ErrorCollector:
    def __init__(self, source: str):
        self.source = source
        self.errors: List[str] = []

    def add(self, msg: str) -> None:
        self.errors.append(msg)

    def raise_if_any(self) -> None:
        if not self.errors:
            return
        shown = self.errors[:MAX_REPORTED_ERRORS]
        more = len(self.errors) - len(shown)
        lines = "\n  - ".join(shown)
        tail = f"\n  ... and {more} more error(s)." if more > 0 else ""
        raise ValidationError(
            f"{len(self.errors)} validation error(s) in {self.source}:\n  - {lines}{tail}"
        )


def _is_int(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _is_finite_number(x: Any) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return False
    if not isinstance(x, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(x))


def _check_bbox(bbox: Any, where: str, errs: _ErrorCollector) -> bool:
    """COCO [x, y, w, h]; finite numbers, w > 0 and h > 0."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        errs.add(f"{where}: bbox must be a list of 4 numbers [x, y, w, h], got {bbox!r}")
        return False
    if not all(_is_finite_number(v) for v in bbox):
        errs.add(f"{where}: bbox contains non-finite or non-numeric values: {bbox!r}")
        return False
    if bbox[2] <= 0 or bbox[3] <= 0:
        errs.add(f"{where}: bbox width and height must be > 0, got {bbox!r}")
        return False
    return True


def load_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"File not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValidationError(f"Invalid JSON in {path}: {e}") from e


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Ground truth
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GroundTruth:
    image_ids: np.ndarray  # sorted unique int64
    categories: Dict[int, str]  # category_id -> canonical name
    annotations: pd.DataFrame  # columns: ann_id, image_id, category_id, x, y, w, h, iscrowd


def parse_ground_truth(data: Mapping[str, Any], source: str = "ground truth") -> GroundTruth:
    errs = _ErrorCollector(source)
    if not isinstance(data, Mapping):
        raise ValidationError(f"{source}: top level must be a JSON object")
    for key in ("images", "categories", "annotations"):
        if key not in data:
            errs.add(f"missing top-level key '{key}'")
        elif not isinstance(data[key], list):
            errs.add(f"top-level key '{key}' must be a list")
    errs.raise_if_any()

    image_ids: List[int] = []
    seen_img = set()
    for i, img in enumerate(data["images"]):
        if not isinstance(img, Mapping) or "id" not in img:
            errs.add(f"images[{i}]: must be an object with an 'id'")
            continue
        iid = img["id"]
        if not _is_int(iid):
            errs.add(f"images[{i}]: id must be an integer, got {iid!r}")
            continue
        if iid in seen_img:
            errs.add(f"images[{i}]: duplicate image id {iid}")
            continue
        seen_img.add(iid)
        image_ids.append(int(iid))

    categories: Dict[int, str] = {}
    for i, cat in enumerate(data["categories"]):
        if not isinstance(cat, Mapping) or "id" not in cat or "name" not in cat:
            errs.add(f"categories[{i}]: must be an object with 'id' and 'name'")
            continue
        cid, name = cat["id"], cat["name"]
        if not _is_int(cid):
            errs.add(f"categories[{i}]: id must be an integer, got {cid!r}")
            continue
        if not isinstance(name, str) or not name.strip():
            errs.add(f"categories[{i}]: name must be a non-empty string")
            continue
        if cid in categories:
            errs.add(f"categories[{i}]: duplicate category id {cid}")
            continue
        categories[int(cid)] = name

    if not image_ids:
        errs.add("no valid images")
    if not categories:
        errs.add("no valid categories")

    rows = []
    seen_ann = set()
    for i, ann in enumerate(data["annotations"]):
        where = f"annotations[{i}]"
        if not isinstance(ann, Mapping):
            errs.add(f"{where}: must be an object")
            continue
        missing = [k for k in ("id", "image_id", "category_id", "bbox") if k not in ann]
        if missing:
            errs.add(f"{where}: missing field(s) {missing}")
            continue
        aid = ann["id"]
        if not _is_int(aid):
            errs.add(f"{where}: id must be an integer")
            continue
        if aid in seen_ann:
            errs.add(f"{where}: duplicate annotation id {aid}")
            continue
        seen_ann.add(aid)
        if not _is_int(ann["image_id"]) or ann["image_id"] not in seen_img:
            errs.add(f"{where}: image_id {ann['image_id']!r} not in images")
            continue
        if not _is_int(ann["category_id"]) or ann["category_id"] not in categories:
            errs.add(f"{where}: category_id {ann['category_id']!r} not in categories")
            continue
        iscrowd = ann.get("iscrowd", 0)
        if iscrowd not in (0, 1) or isinstance(iscrowd, bool):
            errs.add(f"{where}: iscrowd must be 0 or 1, got {iscrowd!r}")
            continue
        if not _check_bbox(ann["bbox"], where, errs):
            continue
        x, y, w, h = (float(v) for v in ann["bbox"])
        rows.append((int(aid), int(ann["image_id"]), int(ann["category_id"]), x, y, w, h, int(iscrowd)))

    errs.raise_if_any()
    annotations = pd.DataFrame(
        rows, columns=["ann_id", "image_id", "category_id", "x", "y", "w", "h", "iscrowd"]
    ).astype({"ann_id": "int64", "image_id": "int64", "category_id": "int64", "iscrowd": "int64"})
    return GroundTruth(
        image_ids=np.array(sorted(image_ids), dtype=np.int64),
        categories=categories,
        annotations=annotations,
    )


def load_ground_truth(path: str | Path) -> GroundTruth:
    return parse_ground_truth(load_json(path), source=str(path))


# --------------------------------------------------------------------------- #
# Prompt sets
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PromptSet:
    id: str
    category_prompts: Dict[int, str]
    description: str = ""


def parse_prompt_sets(
    data: Mapping[str, Any], categories: Mapping[int, str], source: str = "prompt sets"
) -> Dict[str, PromptSet]:
    """Each prompt set must give exactly one text prompt for every GT category.

    Requiring full coverage keeps comparisons between prompt sets
    apples-to-apples (same category population under each prompt set).
    """
    errs = _ErrorCollector(source)
    if not isinstance(data, Mapping) or not isinstance(data.get("prompt_sets"), list):
        raise ValidationError(f"{source}: expected an object with a 'prompt_sets' list")
    out: Dict[str, PromptSet] = {}
    for i, ps in enumerate(data["prompt_sets"]):
        where = f"prompt_sets[{i}]"
        if not isinstance(ps, Mapping):
            errs.add(f"{where}: must be an object")
            continue
        pid = ps.get("id")
        if not isinstance(pid, str) or not pid.strip():
            errs.add(f"{where}: 'id' must be a non-empty string")
            continue
        if pid in out:
            errs.add(f"{where}: duplicate prompt set id '{pid}'")
            continue
        cp = ps.get("category_prompts")
        if not isinstance(cp, Mapping):
            errs.add(f"{where} ('{pid}'): 'category_prompts' must be an object mapping category id -> text")
            continue
        parsed: Dict[int, str] = {}
        bad = False
        for k, v in cp.items():
            try:
                cid = int(k)
            except (TypeError, ValueError):
                errs.add(f"{where} ('{pid}'): category key {k!r} is not an integer")
                bad = True
                continue
            if cid not in categories:
                errs.add(f"{where} ('{pid}'): category {cid} not in ground-truth categories")
                bad = True
                continue
            if not isinstance(v, str) or not v.strip():
                errs.add(f"{where} ('{pid}'): prompt for category {cid} must be a non-empty string")
                bad = True
                continue
            parsed[cid] = v
        missing = sorted(set(categories) - set(parsed))
        if missing:
            errs.add(f"{where} ('{pid}'): no prompt for category id(s) {missing}")
            bad = True
        if not bad:
            out[pid] = PromptSet(id=pid, category_prompts=parsed, description=str(ps.get("description", "")))
    if not out and not errs.errors:
        errs.add("no prompt sets defined")
    errs.raise_if_any()
    return out


def load_prompt_sets(path: str | Path, categories: Mapping[int, str]) -> Dict[str, PromptSet]:
    return parse_prompt_sets(load_json(path), categories, source=str(path))


# --------------------------------------------------------------------------- #
# Detections
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Detections:
    """Validated detections plus the run manifest (which images/prompts were run).

    ``image_ids`` is the explicit list of images the detector was run on.
    Images in this list with no detections are genuine "no detections" cases,
    which matters for recall/AP and for image-level resampling.
    """

    table: pd.DataFrame  # det_id, image_id, prompt_id, category_id, x, y, w, h, score
    image_ids: np.ndarray
    prompt_ids: List[str]
    meta: Dict[str, Any]


def parse_detections(
    data: Mapping[str, Any],
    gt: GroundTruth,
    prompt_sets: Mapping[str, PromptSet],
    source: str = "detections",
    active_prompt_ids: Sequence[str] | None = None,
) -> Detections:
    errs = _ErrorCollector(source)
    if not isinstance(data, Mapping):
        raise ValidationError(f"{source}: top level must be a JSON object")
    meta = data.get("meta")
    dets = data.get("detections")
    if not isinstance(meta, Mapping):
        errs.add("missing or invalid 'meta' object")
    if not isinstance(dets, Iterable) or isinstance(dets, (str, bytes, Mapping)):
        errs.add("missing or invalid 'detections' iterable")
    errs.raise_if_any()

    gt_images = set(int(i) for i in gt.image_ids)
    m_images = meta.get("image_ids")
    m_prompts = meta.get("prompt_ids")
    if not isinstance(m_images, list) or not m_images:
        errs.add("meta.image_ids must be a non-empty list of the image ids the detector was run on")
        m_images = []
    if not isinstance(m_prompts, list) or not m_prompts:
        errs.add("meta.prompt_ids must be a non-empty list of the prompt set ids that were run")
        m_prompts = []
    run_images = set()
    for iid in m_images:
        if not _is_int(iid):
            errs.add(f"meta.image_ids: non-integer id {iid!r}")
        elif iid not in gt_images:
            errs.add(f"meta.image_ids: image {iid} not in ground truth")
        elif iid in run_images:
            errs.add(f"meta.image_ids: duplicate image {iid}")
        else:
            run_images.add(int(iid))
    run_prompts: List[str] = []
    for pid in m_prompts:
        if pid not in prompt_sets:
            errs.add(f"meta.prompt_ids: prompt set {pid!r} not defined in the prompt file")
        elif pid in run_prompts:
            errs.add(f"meta.prompt_ids: duplicate prompt set {pid!r}")
        else:
            run_prompts.append(pid)
    errs.raise_if_any()

    rows = []
    for i, d in enumerate(dets):
        where = f"detections[{i}]"
        if not isinstance(d, Mapping):
            errs.add(f"{where}: must be an object")
            continue
        missing = [k for k in ("image_id", "prompt_id", "category_id", "bbox", "score") if k not in d]
        if missing:
            errs.add(f"{where}: missing field(s) {missing}")
            continue
        if not _is_int(d["image_id"]) or d["image_id"] not in run_images:
            errs.add(f"{where}: image_id {d['image_id']!r} not listed in meta.image_ids")
            continue
        if d["prompt_id"] not in run_prompts:
            errs.add(f"{where}: prompt_id {d['prompt_id']!r} not listed in meta.prompt_ids")
            continue
        if not _is_int(d["category_id"]) or d["category_id"] not in gt.categories:
            errs.add(f"{where}: category_id {d['category_id']!r} not in ground-truth categories")
            continue
        s = d["score"]
        if not _is_finite_number(s) or not (0.0 <= float(s) <= 1.0):
            errs.add(f"{where}: score must be a finite number in [0, 1], got {s!r}")
            continue
        if not _check_bbox(d["bbox"], where, errs):
            continue
        qi = d.get("query_index", -1)  # optional: OWLv2 image-query index (audit only)
        if not _is_int(qi) or qi < -1:
            errs.add(f"{where}: query_index must be a non-negative integer when present, got {qi!r}")
            continue

        # SQLite supplies the original run-wide ID. JSON files retain the
        # historical enumeration-based ID.
        det_id = d.get("det_id", i)
        if not _is_int(det_id) or det_id < 0:
            errs.add(f"{where}: det_id must be a non-negative integer, got {det_id!r}")
            continue

        x, y, w, h = (float(v) for v in d["bbox"])
        rows.append((int(det_id), int(d["image_id"]), str(d["prompt_id"]), int(d["category_id"]),
                     x, y, w, h, float(s), int(qi)))
    errs.raise_if_any()

    table = pd.DataFrame(
        rows, columns=["det_id", "image_id", "prompt_id", "category_id", "x", "y", "w", "h", "score",
                       "query_index"]
    ).astype({"det_id": "int64", "image_id": "int64", "category_id": "int64", "query_index": "int64"})
    selected_prompts = run_prompts if active_prompt_ids is None else list(active_prompt_ids)
    unknown_active = sorted(set(selected_prompts) - set(run_prompts))
    if unknown_active:
        raise ValidationError(
            f"{source}: active prompt IDs are absent from metadata: {unknown_active}"
        )

    if not table.empty and not set(table["prompt_id"]).issubset(set(selected_prompts)):
        raise ValidationError(
            f"{source}: detections contain prompt IDs outside active_prompt_ids"
        )

    return Detections(
        table=table,
        image_ids=np.array(sorted(run_images), dtype=np.int64),
        prompt_ids=selected_prompts,
        meta=dict(meta),
    )


def load_detections(
    path: str | Path,
    gt: GroundTruth,
    prompt_sets: Mapping[str, PromptSet],
    *,
    prompt_ids: Sequence[str] | None = None,
    category_ids: Sequence[int] | None = None,
) -> Detections:
    path = Path(path)

    if path.suffix.lower() == ".sqlite":
        if not path.is_file():
            raise ValidationError(f"File not found: {path}")

        from .sqlite_store import SQLiteDetectionStore

        try:
            with SQLiteDetectionStore(path) as store:
                data = {
                    "meta": store.get_meta(),
                    "detections": store.iter_detections(
                        prompt_ids=prompt_ids,
                        category_ids=category_ids,
                    ),
                }
                return parse_detections(
                    data,
                    gt,
                    prompt_sets,
                    source=str(path),
                    active_prompt_ids=prompt_ids,
                )
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError(
                f"Could not read SQLite detections from {path}: {exc}"
            ) from exc

    if prompt_ids is not None or category_ids is not None:
        raise ValidationError(
            "prompt_ids/category_ids filtering is currently supported only "
            "for SQLite detection files."
        )

    return parse_detections(load_json(path), gt, prompt_sets, source=str(path))


def require_prompts(available: Sequence[str], requested: Sequence[str], what: str) -> None:
    missing = [p for p in requested if p not in available]
    if missing:
        raise ValidationError(
            f"{what}: prompt set(s) {missing} requested but not present in detections "
            f"(available: {list(available)})"
        )
