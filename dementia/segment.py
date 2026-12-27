"""Classical 2D segmentation on isotropic upright slices (0.5 mm pixels), using only the from-scratch `core/` operations.

All thresholds are fractions of a tissue reference brightness P measured in the same image, so they follow each scan's
own brightness. Lengths are in pixels (1 px = 0.5 mm).
"""
from __future__ import annotations

import numpy as np

from core.labeling import label
from core.morphology import CROSS, dilate, disk, erode, fill_holes, opening
from core.preprocess import gaussian_blur


def largest(mask: np.ndarray) -> np.ndarray:
    lab, n = label(mask)
    if n == 0:
        return np.zeros(mask.shape, bool)
    c = np.bincount(lab.ravel())
    c[0] = 0
    return lab == int(np.argmax(c))


def erode_n(mask: np.ndarray, n: int) -> np.ndarray:
    """n erosions with the 3x3 cross (outside the image counts as background)."""
    for _ in range(n):
        mask = erode(mask, CROSS)
    return mask


def convex_hull(mask: np.ndarray) -> np.ndarray:
    """Filled convex hull (Andrew's monotone chain on the row end points, then a half-plane test)."""
    rows = np.flatnonzero(mask.any(1))
    if len(rows) < 3:
        return mask.copy()
    first = mask[rows].argmax(1)
    last = mask.shape[1] - 1 - mask[rows, ::-1].argmax(1)
    pts = sorted({(int(x), int(y)) for y, a, b in zip(rows, first, last) for x in (a, b)})

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def chain(points):
        out = []
        for q in points:
            while len(out) >= 2 and cross(out[-2], out[-1], q) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]

    hull = chain(pts) + chain(pts[::-1])
    y, x = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    inside = np.ones(mask.shape, bool)
    for (x0, y0), (x1, y1) in zip(hull, hull[1:] + hull[:1]):
        inside &= (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) >= 0
    return inside


def _main_objects(mask: np.ndarray, head: np.ndarray, share: float = 0.08) -> np.ndarray:
    """The largest object plus any object of at least `share` of its size whose centre lies in the middle part of the
    head. Large ventricles can cut the brain into two halves, so keeping only the largest object loses a hemisphere."""
    lab, n = label(mask)
    if n == 0:
        return np.zeros(mask.shape, bool)
    c = np.bincount(lab.ravel())
    c[0] = 0
    ys, xs = np.nonzero(head)
    h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
    keep = [int(np.argmax(c))]
    for i in np.flatnonzero(c >= share * c.max()):
        yy, xx = np.nonzero(lab == i)
        if 0.22 < (yy.mean() - ys.min()) / h < 0.88 and 0.15 < (xx.mean() - xs.min()) / w < 0.85:
            keep.append(int(i))
    return np.isin(lab, keep)


def head_and_reference(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(smoothed image, filled head, head shrunk by 11 mm, reference brightness P = 75th percentile inside it)."""
    g = gaussian_blur(gray, 1.0)
    head = fill_holes(largest(g > 0.09))
    inner = erode_n(head, 22)
    p = float(np.percentile(g[inner], 75)) if inner.any() else float("nan")
    return g, head, inner, p


def intracranial_mask(gray: np.ndarray) -> np.ndarray:
    """Brain plus the fluid around and inside it (approximate intracranial region of the slice).

    1. tissue: brightness between 0.55 P and 1.35 P (excludes fluid, air, bone; and fat, which is brighter);
    2. opening with a 3 mm disk cuts thin bridges to scalp, eye muscles and skull base; keep the largest object
       and other large central objects (the hemispheres can be separated by the ventricles);
    3. grow back 3.5 mm inside the tissue to recover the cortex rounded off by the opening;
    4. the convex hull, limited to at least 8 mm inside the head outline, brings back sulci, Sylvian fissures and
       ventricles (the inner skull is close to convex at these levels).
    """
    g, head, _, p = head_and_reference(gray)
    tissue = (g > 0.55 * p) & (g < 1.35 * p) & erode_n(head, 8)
    core = _main_objects(opening(tissue, disk(6)), head)
    grown = core
    for _ in range(7):
        grown = dilate(grown, CROSS) & tissue
    m = fill_holes(core | grown | (convex_hull(core | grown) & erode_n(head, 16)))
    return largest(opening(m, disk(5)))


def dark_pixels(gray: np.ndarray, region: np.ndarray, k: float = 0.5) -> tuple[np.ndarray, float]:
    """Region pixels darker than k times the region's own 75th brightness percentile."""
    g = gaussian_blur(gray, 1.0)
    p = float(np.percentile(g[region], 75))
    return region & (g < k * p), p


def ventricle_candidate(gray: np.ndarray, icv: np.ndarray, k: float = 0.55) -> np.ndarray:
    """Lateral-ventricle candidate at the frontal-horn / ventricular-body levels.

    Dark pixels, opened by 1.5 mm, whose object (a) lies at least 12 mm from the brain edge at its deepest point,
    (b) has at least 70% of its area in a central box of the brain, and (c) is at least 25 mm2. This is a rule on pixels,
    not a validated anatomical segmentation.
    """
    dark, _ = dark_pixels(gray, icv, k)
    obj = opening(dark, disk(3))
    lab, n = label(obj)
    out = np.zeros(icv.shape, bool)
    if n == 0:
        return out
    ys, xs = np.nonzero(icv)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = y1 - y0 + 1, x1 - x0 + 1
    box = np.zeros(icv.shape, bool)
    box[int(y0 + 0.18 * h) : int(y0 + 0.74 * h), int(x0 + 0.24 * w) : int(x0 + 0.76 * w)] = True
    deep = erode_n(icv, 24)
    for i in range(1, n + 1):
        o = lab == i
        a = o.sum()
        if a >= 100 and (o & box).sum() >= 0.7 * a and (o & deep).any():
            out |= o
    return out
