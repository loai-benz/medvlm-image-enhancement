"""The cleaned brain MRI input: one stored OASIS slice -> correct shape -> upright -> brain only -> enhancement.

Order: 1.25x left-right correction -> upright -> choose slices at the same brain level -> brain mask -> same brightness
-> [enhancement] -> soft mask -> fixed 200 mm window. The window has the same size for everyone, so relative head and
brain size is preserved. Version A is the prepared image without enhancement: every other version is compared with it.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from core.enhance import clahe, equalize_hist
from core.morphology import CROSS, SQUARE, dilate, disk
from core.preprocess import bilateral_filter, blackhat_gray
from dementia import segment

LEVELS = (126, 134, 142)  # template levels: midbrain/hippocampus, basal ganglia/atria, frontal horns/ventricular body
NINE = (118, 4)  # nine slices in one question: lowest template level, spacing in mm
FIRST, LAST = 100, 160  # slices available in the Kaggle release
WINDOW = 400  # px = 200 mm
TISSUE_LEVEL = 0.70  # brightness given to the reference P (75th percentile inside the brain mask)
CACHE = Path("cache/dementia")  # per-person files stay here (ignored by git)


# ---------- geometry ----------

def iso_square_upright(gray: np.ndarray, lr_scale: float = 1.25) -> np.ndarray:
    """Undo the flattening of the stored slice (OASIS voxels are 1.25 mm wide left-right), pad to a square and turn it
    90 degrees, so that the front of the head is up. (248, 496) in [0, 1] -> (496, 496), 0.5 mm pixels."""
    u8 = (np.clip(gray, 0.0, 1.0).astype(np.float32) * 255.0).round().astype(np.uint8)
    h, w = u8.shape
    new_h = int(round(h * lr_scale))
    side = max(w, new_h)
    canvas = np.zeros((side, side), dtype=np.float32)
    top, left = (side - new_h) // 2, (side - w) // 2
    canvas[top : top + new_h, left : left + w] = np.asarray(Image.fromarray(u8).resize((w, new_h), Image.Resampling.BICUBIC), np.float32) / 255.0
    return np.ascontiguousarray(np.rot90(canvas))


def load_volume(paths: dict[int, Path]) -> np.ndarray:
    """Slices 100-160 of one person -> uint8 (61, 496, 496), upright."""
    out = []
    for s in range(FIRST, LAST + 1):
        with Image.open(paths[s]) as im:
            g = np.asarray(im.convert("L"), np.float32) / 255.0
        out.append(np.round(iso_square_upright(g) * 255).astype(np.uint8))
    return np.stack(out)


def three_slices(shift: int) -> list[int]:
    """Slice numbers that show the three template levels in this person (`shift` comes from dementia/anatomy.py)."""
    return [int(np.clip(level - shift, FIRST, LAST)) for level in LEVELS]


def nine_slices(shift: int) -> list[int]:
    """The block of nine keeps its spacing and moves as a whole if the scan does not reach."""
    lo, step = NINE
    start = int(np.clip(lo - shift, FIRST, LAST - 8 * step))
    return [start + k * step for k in range(9)]


# ---------- operations ----------

def soft_mask(icv: np.ndarray, head: np.ndarray, not_fat: np.ndarray, grow: int = 8) -> np.ndarray:
    """Brain mask widened by about 4 mm (without fat), so small mask errors do not cut cortex or surface fluid."""
    m = icv
    for i in range(grow):
        m = dilate(m, CROSS if i % 2 else SQUARE)
    return icv | (m & head & not_fat)


def window_center(icv: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(icv)
    return int(round((ys.min() + ys.max()) / 2)), int(round((xs.min() + xs.max()) / 2))


def cut_window(img: np.ndarray, center: tuple[int, int], size: int = WINDOW) -> np.ndarray:
    p = np.pad(img, size // 2)
    return p[center[0] : center[0] + size, center[1] : center[1] + size]


def wm_window(f: np.ndarray, icv: np.ndarray, lo: float = 2.0, hi: float = 90.0, target: float = 0.85) -> np.ndarray:
    """White-matter intensity window: 2nd brain percentile -> 0, 90th -> 0.85, linear in between and beyond, clipped."""
    a, b = np.percentile(f[icv], [lo, hi])
    return np.clip((f - a) / max(b - a, 1e-6) * target, 0, 1).astype(np.float32)


def bilateral(f: np.ndarray) -> np.ndarray:
    """Edge-preserving smoothing. sigma_s 1.5 px (0.75 mm), sigma_r 0.10 at tissue brightness 0.70."""
    return bilateral_filter(f, sigma_s=1.5, sigma_r=0.10)


def _window_blackhat(b: np.ndarray, m: np.ndarray) -> np.ndarray:
    w = wm_window(b, m)
    return np.clip(w - 0.6 * blackhat_gray(w, disk(5)), 0, 1)


ENHANCE = {  # (scaled slice, brain mask) -> enhanced slice
    "A_prepared": lambda f, m: f,
    "B_bilateral": lambda f, m: bilateral(f),
    "C_window": wm_window,
    "D_bilateral_window": lambda f, m: wm_window(bilateral(f), m),
    "E_hist_eq": lambda f, m: equalize_hist(f, mask=m),
    "F_bilateral_clahe": lambda f, m: clahe(bilateral(f), tiles=(8, 8), clip=2.0, mask=m),
    "G_bilateral_window_blackhat": lambda f, m: _window_blackhat(bilateral(f), m),
}
A, D = "A_prepared", "D_bilateral_window"  # no enhancement; the main test
NINE_VERSIONS = (A, D, "F_bilateral_clahe")


def prepare(gray: np.ndarray) -> dict:
    """Mask, reference brightness, scaled image and window centre of one upright slice."""
    g, head, _, _ = segment.head_and_reference(gray)
    icv = segment.intracranial_mask(gray)
    p = float(np.percentile(g[icv], 75))
    return {"icv": icv, "soft": soft_mask(icv, head, g < 1.2 * p), "P": p, "center": window_center(icv),
            "scaled": np.clip(gray * (TISSUE_LEVEL / p), 0, 1).astype(np.float32)}


def render(gray: np.ndarray, version: str, pre: dict | None = None) -> np.ndarray:
    """Final uint8 image (400, 400) of one version. E and F use the soft mask for their histogram, the others the brain mask."""
    q = pre or prepare(gray)
    out = ENHANCE[version](q["scaled"], q["soft"] if version[0] in "EF" else q["icv"])
    return np.round(cut_window(np.where(q["soft"], out, 0), q["center"]) * 255).astype(np.uint8)


# ---------- images of a whole group ----------

def _person(args) -> dict[tuple[str, int], np.ndarray]:
    """(version, number of slices) -> slices x 400 x 400. "mask" is the brain mask of the three slices."""
    paths, shift = args
    vol, out = load_volume(paths), {}
    for numbers, versions in ((three_slices(shift), tuple(ENHANCE)), (nine_slices(shift), NINE_VERSIONS)):
        for s in numbers:
            g = vol[s - FIRST].astype(np.float32) / 255.0
            pre = prepare(g)
            for v in versions:
                out.setdefault((v, len(numbers)), []).append(render(g, v, pre))
            if len(numbers) == 3:
                out.setdefault(("mask", 3), []).append(cut_window(pre["icv"], pre["center"]))
    return {k: np.stack(v) for k, v in out.items()}


def image_file(split: str, version: str, n_slices: int = 3) -> Path:
    return CACHE / "images" / f"{split}_{n_slices}_{version}.npy"


def load_images(split: str, version: str, n_slices: int = 3) -> np.ndarray:
    """People x slices x 400 x 400, uint8, in the order of `data.split_ids()[split]`."""
    return np.load(image_file(split, version, n_slices), mmap_mode="r")


def write_images(split: str, sources: list[dict[int, Path]], shifts: list[int], workers: int = 6) -> None:
    (CACHE / "images").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        people = list(ex.map(_person, zip(sources, shifts)))
    for version, n in people[0]:
        np.save(image_file(split, version, n), np.stack([p[version, n] for p in people]))
