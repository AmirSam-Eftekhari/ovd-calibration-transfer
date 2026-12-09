"""Build ``prompts.json`` and ``contrasts.json`` for COCO from a small contrast spec.

Spec (JSON)::

    {"template": "a photo of {expression}",
     "contrasts": [{"category": "car", "alternate": "automobile",
                    "relation": "synonym", "justification": "..."}]}

* ``base`` prompt set: the template filled with "a/an <COCO category name>" for EVERY category.
* One alternate prompt set per contrast (``alt_<category>``) that changes ONLY that category.
* ``alternate`` gets "a"/"an" prepended by a simple vowel rule unless it already starts with
  "a " / "an "; write the article yourself for irregular words.

The generated manifest is validated with the same checks the pipeline uses. The relations and
justifications in the spec are YOUR scientific claims; this tool does not verify synonymy.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping

from .contrasts import parse_contrasts
from .errors import ValidationError
from .io import load_json, parse_ground_truth, parse_prompt_sets

TEMPLATE_DEFAULT = "a photo of {expression}"


def with_article(word: str) -> str:
    w = word.strip()
    if re.match(r"(?i)^an?\s", w):
        return w
    return ("an " if w[:1].lower() in "aeiou" else "a ") + w


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def build(coco: Mapping[str, Any], spec: Mapping[str, Any]) -> Dict[str, dict]:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_name = {n: i for i, n in cats.items()}
    template = spec.get("template", TEMPLATE_DEFAULT)
    if not isinstance(spec.get("contrasts"), list) or not spec["contrasts"]:
        raise ValidationError("spec must contain a non-empty 'contrasts' list")
    if "{expression}" not in template:
        raise ValidationError("template must contain '{expression}'")
    render = lambda e: template.replace("{expression}", e)  # noqa: E731
    base = {str(i): render(with_article(n)) for i, n in sorted(cats.items())}
    sets: List[dict] = [{"id": "base", "description": f"template {template!r}, COCO category names",
                         "category_prompts": base}]
    contrasts: List[dict] = []
    for k, c in enumerate(spec["contrasts"]):
        missing = [f for f in ("category", "alternate", "relation", "justification") if f not in c]
        if missing:
            raise ValidationError(f"spec.contrasts[{k}] missing field(s) {missing}")
        if c["category"] not in by_name:
            raise ValidationError(f"spec.contrasts[{k}]: category {c['category']!r} is not a COCO category")
        cid = by_name[c["category"]]
        alt_expr = with_article(c["alternate"])
        sid = f"alt_{slug(c['category'])}"
        prompts = dict(base)
        prompts[str(cid)] = render(alt_expr)
        sets.append({"id": sid, "description": f"base with '{c['category']}' -> '{c['alternate']}'",
                     "category_prompts": prompts})
        contrasts.append({
            "contrast_id": f"{slug(c['category'])}__{slug(c['alternate'])}",
            "canonical_prompt_set": "base", "alternate_prompt_set": sid, "target_category_id": cid,
            "canonical_expression": with_article(cats[cid]), "alternate_expression": alt_expr,
            "template": template, "relation": c["relation"], "justification": c["justification"]})
    out = {"prompts.json": {"prompt_sets": sets}, "contrasts.json": {"contrasts": contrasts}}
    gt = parse_ground_truth({"images": [{"id": 1}], "categories": coco["categories"], "annotations": []})
    ps = parse_prompt_sets(out["prompts.json"], gt.categories)
    parse_contrasts(out["contrasts.json"], ps, gt.categories)   # raises on any inconsistency
    return out


def write(coco_path: str | Path, spec_path: str | Path, out_dir: str | Path) -> List[Path]:
    coco = load_json(coco_path)
    if not isinstance(coco, Mapping) or not isinstance(coco.get("categories"), list):
        raise ValidationError(f"{coco_path}: not a COCO annotation file (no 'categories' list)")
    built = build(coco, load_json(spec_path))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, obj in built.items():
        p = out_dir / name
        p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
        paths.append(p)
    return paths
