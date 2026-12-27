"""TB screening conditions: which image MedGemma sees. Only the image changes; the question is always the same.

To try a new enhancement technique, write a function `(case) -> image` (float32 (H, W, 3) in [0, 1]) using the
from-scratch operations in core/, add it to CONDITIONS and to its family in FAMILIES. `case.lung_mask` holds the
manual lung masks. The runner (scripts/run_tb.py) and the demo pick it up automatically.
"""
import numpy as np

from core.enhance import clahe, equalize_hist, gamma_correct
from core.morphology import dilate
from core.preprocess import bilateral_filter, gaussian_blur, median_filter, normalize_percentile, to_gray, unsharp_mask
from tb.data import Case

QUESTION = "Does this chest X-ray show signs of tuberculosis? Answer only: TB or Normal"
LABELS = {"TB": True, "Normal": False}


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.repeat(gray[..., None], 3, axis=-1).astype(np.float32)


def _lungs(case: Case) -> np.ndarray:
    """Union of the two manual lung masks; the whole image if there are none (e.g. an upload in the demo)."""
    m = case.lung_mask.any(axis=0) if case.lung_mask is not None else None
    return m if m is not None and m.any() else np.ones(case.image.shape[:2], bool)


def _inside_lungs(op):
    """Apply `op` to the image but keep its result only inside the lung fields; the rest stays original."""
    def condition(case: Case) -> np.ndarray:
        g = to_gray(case.image)
        return _rgb(np.where(_lungs(case), op(g), g))
    condition.__doc__ = f"{op.__doc__} Lung fields only."
    return condition


def original(case: Case) -> np.ndarray:
    return case.image


# point operations (Lecture 3)
def stretch(g):
    """Percentile contrast stretch: 1st percentile -> 0, 99.5th -> 1."""
    return normalize_percentile(g, 1.0, 99.5)


def hist_eq(g):
    """Global histogram equalisation."""
    return equalize_hist(g)


def gamma_07(g):
    """Gamma correction, gamma 0.7 (brightens the dark lung fields)."""
    return gamma_correct(g, 0.7)


def gamma_15(g):
    """Gamma correction, gamma 1.5 (darkens; spreads the bright end)."""
    return gamma_correct(g, 1.5)


def clahe_8x8(g):
    """CLAHE: 8 x 8 tiles, clip limit 2.0."""
    return clahe(g, tiles=(8, 8), clip=2.0)


# spatial filtering (Lecture 4)
def smooth(g):
    """Gaussian smoothing, sigma 1.5 px."""
    return gaussian_blur(g, 1.5)


def median3(g):
    """3 x 3 median filter."""
    return median_filter(g, 3)


def unsharp(g):
    """Unsharp masking: sigma 2 px, amount 1."""
    return unsharp_mask(g, sigma=2.0, amount=1.0)


def hist_eq_lungs(case: Case) -> np.ndarray:
    """Histogram equalisation with the mapping computed from lung pixels only, applied inside the lungs."""
    g, m = to_gray(case.image), _lungs(case)
    out = g.copy()
    out[m] = equalize_hist(g[m][None, :])[0]
    return _rgb(out)


_WHOLE = {"stretch": stretch, "hist_eq": hist_eq, "gamma_0.7": gamma_07, "gamma_1.5": gamma_15, "clahe": clahe_8x8,
          "smooth": smooth, "median3": median3, "unsharp": unsharp}

def _whole_image(op):
    def condition(case: Case) -> np.ndarray:
        return _rgb(op(to_gray(case.image)))
    condition.__doc__ = op.__doc__
    return condition


CONDITIONS = {"original": original, **{name: _whole_image(op) for name, op in _WHOLE.items()},
              "hist_eq_lungs": hist_eq_lungs, "clahe_lungs": _inside_lungs(clahe_8x8),
              "unsharp_lungs": _inside_lungs(unsharp)}

# ---- techniques built from the lung masks: crops, lung statistics, seamless blends ----

def _square_lung_crop(g: np.ndarray, m: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """Square crop around both lungs (bounding box of the mask = region projections, Lecture 8), enlarged by
    `margin` of its side on every side. Square, so MedGemma's 896 x 896 resize does not distort it. The box is
    shifted to stay inside the image; when it is larger than the image (wide lungs on a landscape X-ray) the
    image is first padded with black, so no lung pixel is ever cut off."""
    rows, cols = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    side = int(np.ceil(max(rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1) * (1 + 2 * margin)))
    py, px = max(side - g.shape[0], 0), max(side - g.shape[1], 0)
    g = np.pad(g, ((py // 2, py - py // 2), (px // 2, px - px // 2)))  # black, only if the box does not fit
    rows, cols = rows + py // 2, cols + px // 2
    y0 = np.clip((rows[0] + rows[-1] + 1 - side) // 2, 0, g.shape[0] - side)
    x0 = np.clip((cols[0] + cols[-1] + 1 - side) // 2, 0, g.shape[1] - side)
    return g[y0 : y0 + side, x0 : x0 + side]


def _crop(op=None):
    """Crop to the lungs, optionally after a whole-image operation `op` on the grey image."""
    def condition(case: Case) -> np.ndarray:
        g = to_gray(case.image) if op is None else op(case)
        return _rgb(_square_lung_crop(g, _lungs(case)))
    return condition


def _lung_window(g: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Intensity windowing (piecewise-linear point operation, Lecture 3): the 1st-99th percentile of the lung
    pixels maps to [0, 1]; brighter bone/mediastinum saturates."""
    lo, hi = np.percentile(g[m], [1, 99])
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def lung_window(case: Case) -> np.ndarray:
    """Window the whole image to the intensity range of the lung fields."""
    g = to_gray(case.image)
    return _rgb(_lung_window(g, _lungs(case)))


def _near_lungs(case: Case, px: int = 15) -> np.ndarray:
    """Lung mask dilated by `px` pixels (3 x 3 dilations), so the lung borders and costophrenic angles stay."""
    m = _lungs(case)
    for _ in range(px):
        m = dilate(m)
    return m


def lungs_only(case: Case) -> np.ndarray:
    """Everything outside the (slightly dilated) lung masks set to black (binary masking, Lecture 7)."""
    g = to_gray(case.image)
    return _rgb(np.where(_near_lungs(case), g, 0.0))


def bilateral(g):
    """Bilateral filter: sigma_s 2 px, sigma_r 0.1 (edge-preserving smoothing)."""
    return bilateral_filter(g, 2.0, 0.1)


def clahe_soft(g):
    """CLAHE: 8 x 8 tiles, clip limit 1.0 (gentler than clahe)."""
    return clahe(g, tiles=(8, 8), clip=1.0)


def _feather(case: Case, sigma: float = 8.0) -> np.ndarray:
    """Lung mask as weights in [0, 1], softened by a Gaussian (sigma px) so a blend leaves no seam at its edge."""
    return gaussian_blur(_lungs(case).astype(np.float32), sigma)


def _blend_in_lungs(op, alpha: float, pre=None):
    """I + alpha * A * (op(I) - I) with A the feathered lung mask: a partial, seamless lung-only enhancement.
    `pre` is an optional whole-image operation applied first (e.g. smoothing)."""
    def condition(case: Case) -> np.ndarray:
        g = to_gray(case.image) if pre is None else pre(to_gray(case.image))
        return _rgb(np.clip(g + alpha * _feather(case) * (op(g) - g), 0, 1))
    return condition


def clahe_mild(g):
    """CLAHE: 4 x 4 tiles, clip limit 1.0 (large tiles, low clip: avoids amplifying normal anatomy)."""
    return clahe(g, tiles=(4, 4), clip=1.0)


def clahe_mild125(g):
    """CLAHE: 4 x 4 tiles, clip limit 1.25."""
    return clahe(g, tiles=(4, 4), clip=1.25)


def dim_outside(case: Case) -> np.ndarray:
    """Attenuate outside the lungs: I * (0.65 + 0.35 * A), lung texture untouched."""
    return _rgb(to_gray(case.image) * (0.65 + 0.35 * _feather(case)))


CONDITIONS |= {
    "clahe_lungs_blend": _blend_in_lungs(clahe_8x8, 0.35),
    "clahe_mild_lungs": _blend_in_lungs(clahe_mild, 1.0),
    "smooth_clahe_mild_lungs": _blend_in_lungs(clahe_mild125, 0.5, pre=smooth),
    "dim_outside": dim_outside,
    "crop_clahe_mild": _crop(lambda c: to_gray(_blend_in_lungs(clahe_mild, 0.35)(c))),
    "crop_lungs": _crop(),
    "crop_smooth": _crop(lambda c: smooth(to_gray(c.image))),
    "crop_lung_window": _crop(lambda c: _lung_window(to_gray(c.image), _lungs(c))),
    "lung_window": lung_window,
    "lungs_only": lungs_only,
    "bilateral": _whole_image(bilateral),
    "clahe_soft_lungs": _inside_lungs(clahe_soft),
}

BEST = "smooth_clahe_mild_lungs"  # confirmed with MedGemma on Shenzhen
NAMES = {  # for the figures and the demo
    "original": "Original",
    "smooth_clahe_mild_lungs": "Smoothing + mild lung CLAHE", "dim_outside": "Dim outside lungs", "lung_window": "Lung windowing",
    "smooth": "Gaussian smoothing", "clahe_lungs_blend": "CLAHE in lungs, 35% blend", "clahe_mild_lungs": "Mild CLAHE in lungs",
    "crop_clahe_mild": "Crop + mild CLAHE", "crop_lungs": "Crop to lungs", "crop_smooth": "Crop + smoothing", "bilateral": "Bilateral filter",
    "clahe_lungs": "CLAHE in lungs", "stretch": "Contrast stretch", "gamma_0.7": "Gamma 0.7 (brighter)", "gamma_1.5": "Gamma 1.5 (darker)",
    "median3": "Median filter", "unsharp": "Unsharp masking", "unsharp_lungs": "Unsharp in lungs", "hist_eq_lungs": "Histogram eq. in lungs",
    "hist_eq": "Histogram equalization", "crop_lung_window": "Crop + lung windowing", "clahe_soft_lungs": "Softer CLAHE in lungs",
    "clahe": "CLAHE", "lungs_only": "Lungs only, rest black"}

# techniques are compared on dev, and the best of each family goes to the test split
FAMILIES = {
    "point": ["stretch", "hist_eq", "gamma_0.7", "gamma_1.5", "clahe", "lung_window"],
    "spatial": ["smooth", "median3", "unsharp", "bilateral"],
    "lung_mask": ["hist_eq_lungs", "clahe_lungs", "unsharp_lungs", "clahe_soft_lungs", "lungs_only",
                  "clahe_lungs_blend", "clahe_mild_lungs", "smooth_clahe_mild_lungs", "dim_outside"],
    "roi_crop": ["crop_lungs", "crop_smooth", "crop_lung_window", "crop_clahe_mild"],
}
CROPPED = {name for name in CONDITIONS if name.startswith("crop_")}  # these change the image size
