"""Dementia classification conditions on 2D T1-weighted axial brain MRI slices (OASIS-1).

Only the input image changes between conditions; the model, question, slices and participants stay identical.
Each condition takes a single slice `np.ndarray` float32 (H, W, 3) in [0, 1] and returns a float32 (H, W, 3) image.
All operations use the from-scratch pure-NumPy implementations in `core/`.
"""
import numpy as np

from core.enhance import clahe, equalize_hist, gamma_correct
from core.preprocess import gaussian_blur, median_filter, normalize_percentile, to_gray, unsharp_mask
from dementia.brain_mask import segment_brain

QUESTION = "Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented"
LABELS = {"Demented": True, "Non-demented": False}


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.repeat(np.clip(gray, 0.0, 1.0)[..., None], 3, axis=-1).astype(np.float32)


# --- Baseline ---

def original(slice_img: np.ndarray) -> np.ndarray:
    """Unmodified axial MRI slice (baseline)."""
    return slice_img


# --- Family 1: Point Operations (Gonzalez & Woods, Ch. 3) ---

def contrast_stretch(slice_img: np.ndarray) -> np.ndarray:
    """Robust percentile linear contrast stretching (1st..99.5th percentile -> [0, 1])."""
    return _rgb(normalize_percentile(to_gray(slice_img), lo=1.0, hi=99.5))


def hist_eq(slice_img: np.ndarray) -> np.ndarray:
    """Global histogram equalisation (CDF-based intensity redistribution)."""
    return _rgb(equalize_hist(to_gray(slice_img)))


def clahe_8x8(slice_img: np.ndarray) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation: 8 x 8 tiles, clip limit 2.0."""
    return _rgb(clahe(to_gray(slice_img), tiles=(8, 8), clip=2.0))


def gamma_bright(slice_img: np.ndarray) -> np.ndarray:
    """Power-law brightening (gamma = 0.6): expands contrast in dark CSF / grey-matter intensities."""
    return _rgb(gamma_correct(to_gray(slice_img), gamma=0.6))


def gamma_dark(slice_img: np.ndarray) -> np.ndarray:
    """Power-law darkening (gamma = 1.5): compresses darks, expands bright white-matter / scalp contrast."""
    return _rgb(gamma_correct(to_gray(slice_img), gamma=1.5))


# --- Family 2: Spatial Filtering (Gonzalez & Woods, Ch. 3) ---

def gaussian_smooth(slice_img: np.ndarray) -> np.ndarray:
    """Isotropic Gaussian low-pass smoothing (sigma = 1.5): attenuates high-frequency MRI noise."""
    return _rgb(gaussian_blur(to_gray(slice_img), sigma=1.5))


def median_smooth(slice_img: np.ndarray) -> np.ndarray:
    """3 x 3 non-linear median filter: suppresses impulse/speckle noise while preserving sharp edges."""
    return _rgb(median_filter(to_gray(slice_img), size=3))


def unsharp(slice_img: np.ndarray) -> np.ndarray:
    """Unsharp masking (sigma = 2.0, amount = 1.5): boosts cortical sulci and ventricular boundary edges."""
    return _rgb(unsharp_mask(to_gray(slice_img), sigma=2.0, amount=1.5))


# --- Family 3: Binary Image Analysis (Morphological Brain Masking + Masked Enhancement) ---

def _apply_brain_mask(slice_img: np.ndarray, enhance_fn=None) -> np.ndarray:
    g = to_gray(slice_img)
    m = segment_brain(g)
    if not m.any():
        return slice_img
    out = enhance_fn(g, m) if enhance_fn is not None else g
    return _rgb(np.where(m, out, 0.0))


def brain_mask_only(slice_img: np.ndarray) -> np.ndarray:
    """Skull-stripped brain parenchyma + interior ventricles (background air, scalp and orbits zeroed)."""
    return _apply_brain_mask(slice_img)


def brain_stretch(slice_img: np.ndarray) -> np.ndarray:
    """Percentile contrast stretch (1..99.5%) computed and applied strictly inside the brain mask."""
    return _apply_brain_mask(slice_img, lambda g, m: normalize_percentile(g, lo=1.0, hi=99.5, mask=m))


def brain_hist_eq(slice_img: np.ndarray) -> np.ndarray:
    """Histogram equalisation computed and applied strictly inside the brain mask (no black-air CDF skew)."""
    return _apply_brain_mask(slice_img, lambda g, m: equalize_hist(g, mask=m))


def brain_clahe(slice_img: np.ndarray) -> np.ndarray:
    """CLAHE (8 x 8, clip 2.0) computed and applied strictly inside the brain mask."""
    return _apply_brain_mask(slice_img, lambda g, m: clahe(g, tiles=(8, 8), clip=2.0, mask=m))


CONDITIONS = {
    "original": original,
    "contrast_stretch": contrast_stretch,
    "hist_eq": hist_eq,
    "clahe": clahe_8x8,
    "gamma_bright": gamma_bright,
    "gamma_dark": gamma_dark,
    "gaussian_smooth": gaussian_smooth,
    "median_smooth": median_smooth,
    "unsharp_mask": unsharp,
    "brain_mask_only": brain_mask_only,
    "brain_stretch": brain_stretch,
    "brain_hist_eq": brain_hist_eq,
    "brain_clahe": brain_clahe,
}

CONDITION_FAMILY = {
    "original": "baseline",
    "contrast_stretch": "point",
    "hist_eq": "point",
    "clahe": "point",
    "gamma_bright": "point",
    "gamma_dark": "point",
    "gaussian_smooth": "spatial",
    "median_smooth": "spatial",
    "unsharp_mask": "spatial",
    "brain_mask_only": "binary",
    "brain_stretch": "binary",
    "brain_hist_eq": "binary",
    "brain_clahe": "binary",
}
