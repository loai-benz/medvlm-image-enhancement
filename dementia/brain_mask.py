"""From-scratch binary morphological brain masking (skull-stripping) for 2D axial T1-weighted MRI slices.

Uses only pure-NumPy course operations in `core/` (Gaussian smoothing, Otsu thresholding, binary erosion/dilation,
morphological opening/closing, hole filling, and two-pass connected-component labelling).

Pipeline:
1. Smooth slightly (sigma=1.0) and threshold below global Otsu to isolate the solid head silhouette (`fill_holes`).
2. Peel the outer scalp + skull rim using a physically isotropic 2:1 separable erosion (matching the 496x248
   horizontal aspect ratio of OASIS-1 Kaggle slices).
3. Exclude residual ultra-bright scalp/retro-orbital fat (> 0.68) and pure air, apply morphological opening to
   sever thin bridges to orbits/scalp, keep the largest connected component (central brain parenchyma), and
   restore interior dark CSF ventricles/sulci via `closing` + `fill_holes`.
"""
import numpy as np

from core.labeling import label
from core.morphology import closing, dilate, disk, erode, fill_holes, opening
from core.preprocess import gaussian_blur, otsu_threshold, to_gray

_MIN_RANGE = 0.05  # blank / nearly constant slice guard
_SCALP_CAP = 0.68  # subcutaneous scalp and retro-orbital fat sit above brain white-matter intensities
_MIN_BRAIN_HEAD_FRAC = 0.35


def _largest_cc(mask: np.ndarray) -> np.ndarray:
    lab, n = label(mask)
    if n == 0:
        return np.zeros_like(mask, bool)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == int(np.argmax(counts))


def segment_brain(image: np.ndarray) -> np.ndarray:
    """Return a bool (H, W) intracranial brain mask (including interior dark CSF ventricles/sulci,
    excluding background air, bright scalp ring, skull, and orbits)."""
    gray = to_gray(image)
    lo, hi = np.percentile(gray, [1.0, 99.5])
    if hi - lo < _MIN_RANGE:
        return np.zeros(gray.shape, bool)

    g = gaussian_blur(gray, sigma=1.0)
    t_air = otsu_threshold(g) * 0.75
    head = fill_holes(_largest_cc(closing(g > t_air, disk(3))))
    if not head.any():
        return np.zeros(gray.shape, bool)

    # Scale peel radii gracefully if slice dimensions differ from OASIS-1 248x496
    h, w = gray.shape
    if h >= 180 and w >= 300:
        inner = erode(erode(erode(head, disk(5)), disk(4)), np.ones((1, 15), bool))
    else:
        inner = erode(head, disk(max(1, min(h, w) // 25)))
    if not inner.any():
        return head

    tissue = inner & (g > t_air) & (g < _SCALP_CAP)
    core = _largest_cc(opening(tissue, disk(3)))
    if not core.any():
        return fill_holes(_largest_cc(inner))

    brain = fill_holes(closing(core, disk(5))) & inner
    brain = fill_holes(dilate(brain, disk(2))) & inner
    if brain.sum() / max(head.sum(), 1) < _MIN_BRAIN_HEAD_FRAC:
        brain = fill_holes(_largest_cc(inner))
    return brain.astype(bool)
