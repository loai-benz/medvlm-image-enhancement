"""Repeat people: combines the three checks written by overlap.py. No diagnosis is read."""
from __future__ import annotations

import json
from pathlib import Path

from dementia import data
from dementia.nine import clinical

OUT = Path("cache/oasis2/overlap")


def same_people(similar: float = 0.70, same_scan: float = 0.90) -> dict[str, dict[str, set[str]]]:
    """OASIS-2 person -> OASIS-1 person(s), by each of three checks. Any one of them is enough to count as a repeat person."""
    clin = data.load_clinical(data.ROOT / data.CLINICAL_CSV)
    out: dict[str, dict[str, set[str]]] = {"similar image": {}, "same scan": {}, "same table row": {}}
    for f in ("pairs.json", "pairs_recheck.json"):
        for a, b, r in json.loads((OUT / f).read_text()):
            if not a.startswith("slab:") and r > similar:
                out["similar image"].setdefault(b[:9], set()).add(a)
    for a, b, r in json.loads((OUT / "identical.json").read_text()):
        if r > same_scan:
            out["same scan"].setdefault(b[:9], set()).add(a)
    for v, x in clinical.matching_fields().items():
        for s, c in clin.items():
            if c.sex == x["sex"] and c.age == x["age"] and abs(c.etiv - x["etiv"]) <= 1:
                out["same table row"].setdefault(v[:9], set()).add(s)
    return out
