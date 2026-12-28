"""The primary MRI experiment. Match the TB operations on a brain mask, plus three MRI pipelines."""
import numpy as np
from PIL import Image

from core.enhance import clahe, equalize_hist, gamma_correct
from core.morphology import dilate
from core.preprocess import (bilateral_filter, gaussian_blur, median_filter, normalize_percentile,
                             to_gray, unsharp_mask)
from dementia.brain_mask import segment_brain
from dementia.nine import preparation as mri

# Tuples fix the order used for exact ties. The original is never a candidate.
FAMILIES = {
    "point": ("stretch", "hist_eq", "gamma_0.7", "gamma_1.5", "clahe", "brain_window"),
    "spatial": ("smooth", "median3", "unsharp", "bilateral"),
    "brain_mask": ("hist_eq_brain", "clahe_brain", "unsharp_brain", "clahe_soft_brain",
                   "brain_only", "clahe_brain_blend", "clahe_mild_brain", "smooth_clahe_mild_brain", "dim_outside"),
    "roi_crop": ("crop_brain", "crop_smooth", "crop_brain_window", "crop_clahe_mild"),
    "mri_preparation": ("upright", "normalize", "A_prepared"),
}
CONDITIONS = ("original", *(k for group in FAMILIES.values() for k in group))
NEEDS_MASK = {"brain_window", *FAMILIES["brain_mask"], *FAMILIES["roi_crop"]}


def brain_crop(image, mask):
    """Same 5% square margin as TB. Keep a common stack size for all nine slices."""
    rows, cols = np.where(mask)
    side = int(np.ceil(max(np.ptp(rows)+1, np.ptp(cols)+1) * 1.1))
    padding = [max(0, side-n) for n in image.shape]
    padded = np.pad(image, [(n//2, n-n//2) for n in padding])
    y, x = (int(np.clip((v.min()+v.max()+1-side)//2 + pad//2, 0, size-side))
            for v, pad, size in zip((rows, cols), padding, padded.shape))
    return padded[y:y+side, x:x+side]


def render(raw, names=None):
    """Follow the TB parameter settings. Each operation starts from the same released pixels."""
    wanted = set(CONDITIONS if names is None else names)
    if raw.ndim != 2 or raw.dtype != np.uint8 or not wanted or not wanted <= set(CONDITIONS):
        raise ValueError("Expected a grayscale uint8 image and known nine-slice conditions")
    special = wanted & {"original", *FAMILIES["mri_preparation"]}
    out = mri.render(raw, special) if special else {}
    if wanted == special:
        return out
    # Match the grayscale conversion in the TB adapter, including float32 rounding.
    g = to_gray(np.repeat((raw.astype(np.float32) / 255)[..., None], 3, axis=2))
    if wanted & NEEDS_MASK:
        mask = segment_brain(g)
        if not mask.any():
            raise mri.InvalidMask("Empty brain mask")
    cache = {}

    def get(key, compute):
        if key not in cache:
            cache[key] = compute()
        return cache[key]

    def smooth():
        return get("smooth", lambda: gaussian_blur(g, 1.5))

    def sharp():
        return get("unsharp", lambda: unsharp_mask(g, sigma=2., amount=1.))

    def local():
        return get("clahe", lambda: clahe(g, tiles=(8, 8), clip=2.))

    def weight():
        return get("weight", lambda: gaussian_blur(mask.astype(np.float32), 8.))

    def blend(base, filtered, alpha):
        return np.clip(base + alpha * weight() * (filtered - base), 0, 1)

    def window():
        low, high = np.percentile(g[mask], [1, 99])
        if high <= low:
            raise mri.InvalidMask("Constant brain window")
        return np.clip((g-low) / max(high-low, 1e-6), 0, 1).astype(np.float32)

    def masked_hist():
        result = g.copy()
        result[mask] = equalize_hist(g[mask][None, :])[0]
        return result

    def brain_only():
        region = mask
        for _ in range(15):
            region = dilate(region)
        return np.where(region, g, 0.)

    def mild():
        return get("mild", lambda: clahe(g, tiles=(4, 4), clip=1.))

    transforms = {
        "stretch": lambda: normalize_percentile(g, 1., 99.5),
        "hist_eq": lambda: equalize_hist(g),
        "gamma_0.7": lambda: gamma_correct(g, .7),
        "gamma_1.5": lambda: gamma_correct(g, 1.5),
        "clahe": local, "brain_window": window, "smooth": smooth, "unsharp": sharp,
        "median3": lambda: median_filter(g, 3), "bilateral": lambda: bilateral_filter(g, 2., .1),
        "hist_eq_brain": masked_hist, "clahe_brain": lambda: np.where(mask, local(), g),
        "unsharp_brain": lambda: np.where(mask, sharp(), g),
        "clahe_soft_brain": lambda: np.where(mask, clahe(g, tiles=(8, 8), clip=1.), g),
        "brain_only": brain_only, "clahe_brain_blend": lambda: blend(g, local(), .35),
        "clahe_mild_brain": lambda: blend(g, mild(), 1.),
        "smooth_clahe_mild_brain": lambda: blend(smooth(), clahe(smooth(), tiles=(4, 4), clip=1.25), .5),
        "dim_outside": lambda: g * (.65 + .35 * weight()),
        "crop_brain": lambda: g, "crop_smooth": smooth, "crop_brain_window": window,
        "crop_clahe_mild": lambda: to_gray(np.repeat(blend(g, mild(), .35)[..., None], 3, axis=2)),
    }
    for name in wanted - special:
        image = transforms[name]()
        crop = name in FAMILIES["roi_crop"]
        if crop:
            image = brain_crop(image, mask)
        if not np.isfinite(image).all():
            raise ValueError(f"Invalid pixels in {name}")
        pixels = np.rint(np.clip(image, 0, 1)*255).astype(np.uint8)
        if crop:
            pixels = np.asarray(Image.fromarray(pixels).resize((max(raw.shape),)*2, Image.Resampling.BILINEAR))
        out[name] = pixels
    return {k: out[k] for k in CONDITIONS if k in wanted}
