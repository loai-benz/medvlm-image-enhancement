"""Native volumes for scoring, plus JPEG-compatible copies for registration only."""
import struct
from pathlib import Path

import numpy as np

from dementia import prepare as P
from dementia.longitudinal import SHAPE, slice_jpg


def load_raw(img: Path | str) -> np.ndarray:
    """Analyze (OASIS-1, int16) or NIfTI pair (OASIS-2, float32) -> float32 array, left-right x up-down x front-back."""
    h = Path(img).with_suffix(".hdr").read_bytes()
    e = ">" if struct.unpack(">i", h[:4])[0] == 348 else "<"
    dims, kind = struct.unpack(e + "3h", h[42:48]), struct.unpack(e + "h", h[70:72])[0]
    size = struct.unpack(e + "3f", h[80:92])
    if dims != SHAPE[::-1] or not np.allclose(size, (1, 1, 1.25), atol=0.01) or kind not in (4, 16):
        raise ValueError(f"unexpected scan format: {dims} {size} type {kind}")
    a = np.fromfile(img, e + {4: "i2", 16: "f4"}[kind])
    return a.reshape(SHAPE).astype(np.float32)


def volume(img: Path | str) -> np.ndarray:
    """61 x 496 x 496 uint8, slices 100-160, upright: the same array `dementia.prepare.load_volume` makes from JPGs."""
    v = np.clip(load_raw(img), 0, None)
    return np.stack([np.round(P.iso_square_upright(slice_jpg(v[:, k, :]) / 255.0) * 255).astype(np.uint8) for k in range(P.FIRST, P.LAST + 1)])
