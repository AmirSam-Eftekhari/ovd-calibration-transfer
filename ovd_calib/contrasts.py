"""Isolated lexical contrasts: exactly one category prompt changes.

A *contrast* pairs a canonical prompt set with an alternate prompt set that
differ **only** in the prompt of ``target_category_id``. Both prompts must be
the same ``template`` with a different ``{expression}`` filled in, e.g.

    template            "a photo of {expression}"
    canonical_expression "a car"        -> "a photo of a car"
    alternate_expression "an automobile" -> "a photo of an automobile"

The indefinite article belongs to the expression because it depends on the
word that follows it ("a car" / "an automobile"); everything else in the
template is identical.

Every contrast must state its lexical ``relation`` and a non-empty
``justification``. Only relations listed in the experiment config
(``experiment.include_relations``, default ``[synonym]``) enter the main
analysis; hyponyms ("puppy" for dog), hypernyms ("animal") or other
non-synonym pairs are not treated as strict synonyms unless the user includes
them explicitly. Excluded contrasts are reported, not silently dropped.

Manifest format (JSON)::

    {"contrasts": [{
        "contrast_id": "car__automobile",
        "canonical_prompt_set": "base",
        "alternate_prompt_set": "alt_car",
        "target_category_id": 3,
        "canonical_expression": "a car",
        "alternate_expression": "an automobile",
        "template": "a photo of {expression}",
        "relation": "synonym",
        "justification": "Standard dictionary synonyms for a passenger motor vehicle."
    }]}
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping

from .io import PromptSet, _ErrorCollector, _is_int, load_json
from .errors import ValidationError

PLACEHOLDER = "{expression}"
RELATIONS = ("synonym", "spelling_variant", "near_synonym", "hyponym", "hypernym", "other")
REQUIRED_FIELDS = (
    "contrast_id", "canonical_prompt_set", "alternate_prompt_set", "target_category_id",
    "canonical_expression", "alternate_expression", "template", "relation", "justification",
)


@dataclass(frozen=True)
class Contrast:
    contrast_id: str
    canonical_prompt_set: str
    alternate_prompt_set: str
    target_category_id: int
    canonical_expression: str
    alternate_expression: str
    template: str
    relation: str
    justification: str

    def render(self, expression: str) -> str:
        return self.template.replace(PLACEHOLDER, expression)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _nonempty_str(x: Any) -> bool:
    return isinstance(x, str) and x.strip() != ""


def parse_contrasts(
    data: Mapping[str, Any],
    prompt_sets: Mapping[str, PromptSet],
    categories: Mapping[int, str],
    source: str = "contrasts",
) -> List[Contrast]:
    errs = _ErrorCollector(source)
    if not isinstance(data, Mapping) or not isinstance(data.get("contrasts"), list):
        raise ValidationError(f"{source}: expected an object with a 'contrasts' list")
    if not data["contrasts"]:
        raise ValidationError(f"{source}: 'contrasts' is empty")

    out: List[Contrast] = []
    seen_ids, seen_pairs = set(), set()
    for i, c in enumerate(data["contrasts"]):
        where = f"contrasts[{i}]"
        if not isinstance(c, Mapping):
            errs.add(f"{where}: must be an object")
            continue
        missing = [k for k in REQUIRED_FIELDS if k not in c]
        if missing:
            errs.add(f"{where}: missing field(s) {missing}")
            continue
        unknown = sorted(set(c) - set(REQUIRED_FIELDS))
        if unknown:
            errs.add(f"{where}: unknown field(s) {unknown}")
            continue
        cid = c["contrast_id"]
        if not _nonempty_str(cid):
            errs.add(f"{where}: contrast_id must be a non-empty string")
            continue
        where = f"{where} ('{cid}')"
        if cid in seen_ids:
            errs.add(f"{where}: duplicate contrast_id")
            continue
        seen_ids.add(cid)

        can, alt = c["canonical_prompt_set"], c["alternate_prompt_set"]
        tgt = c["target_category_id"]
        bad = False
        for name, ps in (("canonical_prompt_set", can), ("alternate_prompt_set", alt)):
            if not isinstance(ps, str) or ps not in prompt_sets:
                errs.add(f"{where}: {name} {ps!r} is not a defined prompt set")
                bad = True
        if not bad and can == alt:
            errs.add(f"{where}: canonical and alternate prompt sets are the same ({can!r})")
            bad = True
        if not _is_int(tgt) or tgt not in categories:
            errs.add(f"{where}: target_category_id {tgt!r} is not a ground-truth category")
            bad = True
        tmpl = c["template"]
        if not isinstance(tmpl, str) or tmpl.count(PLACEHOLDER) != 1:
            errs.add(f"{where}: template must be a string containing '{PLACEHOLDER}' exactly once")
            bad = True
        for k in ("canonical_expression", "alternate_expression", "justification"):
            if not _nonempty_str(c[k]):
                errs.add(f"{where}: {k} must be a non-empty string")
                bad = True
        if c["relation"] not in RELATIONS:
            errs.add(f"{where}: relation {c['relation']!r} not one of {list(RELATIONS)}")
            bad = True
        if bad:
            continue
        if c["canonical_expression"].strip().casefold() == c["alternate_expression"].strip().casefold():
            errs.add(f"{where}: canonical and alternate expressions are identical")
            continue
        pair = (can, alt, int(tgt))
        if pair in seen_pairs:
            errs.add(f"{where}: another contrast already uses prompt sets {can!r}/{alt!r} for category {tgt}")
            continue
        seen_pairs.add(pair)

        con = Contrast(
            contrast_id=cid, canonical_prompt_set=can, alternate_prompt_set=alt,
            target_category_id=int(tgt), canonical_expression=c["canonical_expression"],
            alternate_expression=c["alternate_expression"], template=tmpl,
            relation=c["relation"], justification=c["justification"],
        )
        p_can = prompt_sets[can].category_prompts
        p_alt = prompt_sets[alt].category_prompts
        # 1) exactly the target category differs
        differing = sorted(k for k in categories if p_can[k] != p_alt[k])
        if differing != [con.target_category_id]:
            others = [k for k in differing if k != con.target_category_id]
            if others:
                errs.add(f"{where}: prompt sets {can!r} and {alt!r} also differ for non-target "
                         f"category id(s) {others}; a contrast must change exactly one category prompt")
            if con.target_category_id not in differing:
                errs.add(f"{where}: prompt sets {can!r} and {alt!r} do not differ for the target "
                         f"category {con.target_category_id}")
            continue
        # 2) both prompts are the declared template with the declared expressions
        for side, ps_id, expr, prompts in (("canonical", can, con.canonical_expression, p_can),
                                           ("alternate", alt, con.alternate_expression, p_alt)):
            expected = con.render(expr)
            actual = prompts[con.target_category_id]
            if actual != expected:
                errs.add(f"{where}: {side} prompt in set {ps_id!r} is {actual!r}, expected "
                         f"{expected!r} from template {tmpl!r}")
                bad = True
        if not bad:
            out.append(con)
    errs.raise_if_any()
    return out


def load_contrasts(path: str | Path, prompt_sets: Mapping[str, PromptSet],
                   categories: Mapping[int, str]) -> List[Contrast]:
    return parse_contrasts(load_json(path), prompt_sets, categories, source=str(path))
