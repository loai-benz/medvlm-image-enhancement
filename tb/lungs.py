"""Automatic lung-field segmentation (optional): marker-controlled watershed, all from scratch (lectures 3, 7-9).

The Montgomery set ships manual lung masks, which the proposal uses to restrict processing to the lung fields.
`segment()` is a fully automatic alternative (no expert input): Dice 0.88 on the 10 tuning X-rays and 0.84 on the
128 evaluation X-rays. Use it if you want a pipeline that would also work on X-rays without manual masks.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image

from core.labeling import label
from core.morphology import closing, dilate, disk, distance_transform, fill_holes, opening
from core.preprocess import gaussian_blur, normalize_percentile, otsu_threshold, to_gray
from core.watershed import watershed
from medvlm.metrics import dice
from tb.data import Case


@dataclass(frozen=True)
class LungParams:
    work_side: int = 256
    sigma: float = 1.5
    seed_depth: int = 12  # (tuned) lung seeds: dark pixels deeper than this inside the Otsu dark mask (px at work_side)
    seed_rows: tuple[float, float] = (0.2, 0.7)  # seed centroids must lie in this band of image rows
    bright: float = 0.55  # (tuned) background seeds: bone / mediastinum / abdomen brighter than this
    air: float = 0.12  # background seeds: outside air darker than this that touches the border
    close_r: int = 3
    min_lung_frac: float = 0.02  # each lung covers at least this fraction of the image
    top_frac: float = 0.05  # top rows that are never lung (tuning lungs start at >= 8% of the height)
    min_range: float = 0.05  # raw grey range (p1..p99.5) below this = blank image
    min_contrast: float = 0.05  # tissue just around the lungs minus lung grey level


DEFAULT_PARAMS = LungParams()
PARAM_GRID = {"seed_depth": [8, 10, 12], "bright": [0.55, 0.6, 0.65]}



def _resize_mask(m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127



def _seed(labels: np.ndarray, n: int, side: int, p: LungParams, inner_only: bool = True) -> np.ndarray | None:
    """Largest deep-dark core in the middle row band on one side of the image midline."""
    h, w = labels.shape
    best, area = None, 0
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labels == i)
        if inner_only and (ys.min() == 0 or ys.max() == h - 1 or xs.min() == 0 or xs.max() == w - 1):
            continue  # a core on the image edge is outside air (once the top and midline are cut away)
        if p.seed_rows[0] * h <= ys.mean() <= p.seed_rows[1] * h and (xs.mean() < w / 2) == (side == 0) and len(ys) > area:
            best, area = labels == i, len(ys)
    return best


def _border_components(mask: np.ndarray) -> np.ndarray:
    """The connected components of `mask` that touch the image border."""
    labels, _ = label(mask)
    ids = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, ids[ids > 0])


def segment(image: np.ndarray, p: LungParams | None = None) -> np.ndarray | None:
    """Automatic lung masks: bool (2, H, W), the patient's right and left lung, or None when the checks fail.

    On films with mid-grey lungs and black air around the body, Otsu separates body from air instead of lungs from
    tissue and the first attempt finds no lungs. The second attempt removes that air, stretches the contrast of the
    body alone and repeats the same steps."""
    p = p or DEFAULT_PARAMS
    gray = to_gray(image)
    h, w = gray.shape
    lo, hi = np.percentile(gray, [1, 99.5])
    if hi - lo < p.min_range:  # blank or nearly constant image: no anatomy to segment
        return None
    scale = min(1.0, p.work_side / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    g = gaussian_blur(normalize_percentile(np.asarray(Image.fromarray(gray).resize(size, Image.BILINEAR), np.float32)), p.sigma)
    masks = _watershed_lungs(g, np.ones(g.shape, bool), p)
    if masks is None:
        body = ~_border_components(g < otsu_threshold(g))
        if body.any():
            a, b = np.percentile(g[body], [1, 99.5])
            if b > a:
                masks = _watershed_lungs(np.where(body, np.clip((g - a) / (b - a), 0, 1), 0).astype(np.float32), body, p)
    return None if masks is None else np.stack([_resize_mask(m, (w, h)) for m in masks])


def _watershed_lungs(g: np.ndarray, body: np.ndarray, p: LungParams) -> tuple[np.ndarray, np.ndarray] | None:
    """Marker-controlled watershed (L9): lung seeds from the distance transform of the Otsu dark mask inside `body`,
    background seeds on bright tissue, the image frame and outside air; flooding the intensity surface stops each
    lung at the bright ridges (ribs, clavicles, body edge) where it meets the background."""
    dark = opening((g < otsu_threshold(g[body])) & body, disk(3))
    if not dark.any() or dark.all():
        return None
    gh, gw = g.shape
    never_lung = np.zeros(g.shape, bool)
    never_lung[: max(1, int(p.top_frac * gh)), :] = True  # the apices start lower
    never_lung[:, gw // 2 - 1 : gw // 2 + 2] = True  # the mediastinum separates the lungs at the midline
    dark &= ~never_lung  # so a dark region joining both lungs over the top still gives one seed per lung
    if not dark.any():
        return None
    cores, n = label(distance_transform(dark) > p.seed_depth)
    seeds = []
    for side in (0, 1):  # image left = patient's right lung
        seed = _seed(cores, n, side, p)
        seeds.append(seed if seed is not None else _seed(cores, n, side, p, inner_only=False))
    if any(s is None for s in seeds):
        return None
    markers = np.zeros(g.shape, np.int32)
    markers[g > p.bright] = 3
    markers[[0, -1], :] = 3
    markers[:, [0, -1]] = 3
    markers[never_lung] = 3
    markers[_border_components(g < p.air)] = 3
    markers[seeds[0]], markers[seeds[1]] = 1, 2
    flooded = watershed(g.astype(np.float32), markers, np.ones(g.shape, bool))
    right, left = (fill_holes(closing(flooded == k, disk(p.close_r))) for k in (1, 2))
    both = right | left
    if (min(right.sum(), left.sum()) < p.min_lung_frac * g.size
            or g[dilate(both, disk(4)) & ~both].mean() - g[both].mean() < p.min_contrast):  # lungs must be darker
        return None
    return right, left


def segmentation_dice(case: Case, mask: np.ndarray | None) -> float | None:
    """Dice of both lungs together against the expert masks; a failed segmentation (None) scores 0."""
    if case.lung_mask is None:
        return None
    pred = np.zeros(case.lung_mask.shape[1:], bool) if mask is None else mask[0] | mask[1]
    return dice(pred, case.lung_mask[0] | case.lung_mask[1])
