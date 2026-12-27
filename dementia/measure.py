"""Two simple measurements without any AI model: how much of the brain area is dark, and how much of it lies in the centre.

Each person is first matched to a template built from the 66 people used to choose (dementia/anatomy.py), so that the
same brain levels are measured in everyone. No diagnosis is read here. These are pixel counts on 2D slices, not a
medical measurement of fluid.
"""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dementia import anatomy, prepare as P, segment as G

DARK, VENT = "dark_fraction", "ventricular_ratio"
MEASURES = (DARK, VENT)
VENT_LEVELS = (140, 141, 142, 143, 144)
TEMPLATE = P.CACHE / "template.npz"


def _profile(paths: dict[int, Path]) -> np.ndarray:
    return anatomy.midsagittal(P.load_volume(paths))


def build_template(sources: list[dict[int, Path]], workers: int = 6) -> None:
    with ProcessPoolExecutor(workers) as ex:
        r = anatomy.match_levels(list(ex.map(_profile, sources)))
    TEMPLATE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TEMPLATE, template=r["template"], valid=r["template_valid"])


def measure_volume(vol: np.ndarray, template: np.ndarray, valid: np.ndarray) -> dict:
    """vol: 61 x 496 x 496 uint8, slices 100-160, 0.5 mm, upright."""
    shift = anatomy.register(anatomy.midsagittal(vol), template, valid)[2] * anatomy.STEP_Z

    def share(level, dark_pixels):
        gray = vol[int(np.clip(level - shift, P.FIRST, P.LAST)) - P.FIRST].astype(np.float32) / 255.0
        icv = G.intracranial_mask(gray)
        return float(dark_pixels(gray, icv).sum() / icv.sum())

    return {DARK: float(np.mean([share(L, lambda g, m: G.dark_pixels(g, m)[0]) for L in P.LEVELS])),
            VENT: float(np.median([share(L, G.ventricle_candidate) for L in VENT_LEVELS])), "level_shift": int(shift)}


def _one(args) -> dict:
    return measure_volume(P.load_volume(args[0]), *args[1:])


def file(split: str) -> Path:
    return P.CACHE / f"measurements_{split}.csv"


def measure_group(split: str, ids: list[str], sources: list[dict[int, Path]], workers: int = 6) -> None:
    t = np.load(TEMPLATE)
    with ProcessPoolExecutor(workers) as ex:
        rows = [{"case": i, **r} for i, r in zip(ids, ex.map(_one, [(s, t["template"], t["valid"]) for s in sources]))]
    with open(file(split), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(split: str) -> list[dict]:
    with open(file(split)) as f:
        return [{"case": r["case"], DARK: float(r[DARK]), VENT: float(r[VENT]), "level_shift": int(r["level_shift"])} for r in csv.DictReader(f)]
