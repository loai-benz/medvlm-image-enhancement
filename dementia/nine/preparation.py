"""MRI preparation conditions, applied separately from the raw-image filters."""
import numpy as np
from PIL import Image

from dementia import prepare as P


class InvalidMask(ValueError):
    """A region-dependent condition cannot be evaluated on this slice."""


def _region(upright, native):
    # V3 morphology is defined on a 0.5 mm grid. Use that grid only to
    # estimate masks. Filtering, intensity statistics and cropping stay native.
    work = upright
    if native:
        work = np.asarray(Image.fromarray(upright).resize((512, 512), Image.Resampling.BILINEAR))
    g, head, _, _ = P.segment.head_and_reference(work)
    icv = P.segment.intracranial_mask(work)
    if not icv.any():
        raise InvalidMask("Empty intracranial mask")
    if native:
        icv, head, g = (x[1::2, 1::2] for x in (icv, head, g))
    if not icv.any():
        raise InvalidMask("Empty native mask")
    level = float(np.percentile(g[icv], 75))
    if not np.isfinite(level) or level <= 0:
        raise InvalidMask("Invalid tissue reference")
    soft = P.soft_mask(icv, head, g < 1.2 * level, grow=4 if native else 8)
    return icv, soft, P.window_center(icv), np.clip(upright * (P.TISSUE_LEVEL / level), 0, 1)


def render(raw, names):
    out = {"original": raw.copy()} if "original" in names else {}
    if names == {"original"}:
        return out
    upright = P.iso_square_upright(raw.astype(np.float32) / 255)
    images = {}
    if "upright" in names:
        images["upright"] = upright
    if names & {"normalize", "A_prepared"}:
        native = raw.shape == (128, 256)
        _, soft, center, scaled = _region(upright, native)
        if "normalize" in names:
            images["normalize"] = scaled
        if "A_prepared" in names:
            images["A_prepared"] = P.cut_window(np.where(soft, scaled, 0), center, 200 if native else P.WINDOW)
    for name, image in images.items():
        if not np.isfinite(image).all():
            raise ValueError(f"Nonfinite pixels in {name}")
        out[name] = np.round(np.clip(image, 0, 1) * 255).astype(np.uint8)
    return out
