"""Contrast enhancement (Lecture 3): gamma correction, histogram equalisation and CLAHE, from scratch.

Conventions used in every function below:
    H, W   image height / width in pixels
    n      number of histogram bins (256 for an 8-bit-like image)
    gray   2-D float array of shape (H, W) with intensities in [0, 1]
    mask   optional (H, W) bool; statistics use only its pixels, and pixels outside it stay unchanged
"""
import numpy as np


def _quantize(gray: np.ndarray, n: int) -> np.ndarray:
    """Quantise float intensities to integer histogram bins.

    gray: (H, W) float in [0, 1]  ->  returns (H, W) int64 in [0, n-1]
    """
    # scale [0, 1] to [0, n], truncate to int; clip puts the value 1.0 (bin n) into bin n-1
    return np.clip((gray * n).astype(np.int64), 0, n - 1)


def _lut(values: np.ndarray, n: int, clip: float | None) -> np.ndarray:
    """Equalisation mapping (bin -> [0, 1]) for one region, with an optional clip limit.

    values: (K,) int bins of the K pixels in the region (already flattened)
    returns: (n,) float32 lookup table; lut[bin] is the new intensity in [0, 1]
    """
    # histogram: hist[k] = number of pixels in bin k.  shape (n,)
    hist = np.bincount(values, minlength=n).astype(np.float64)
    if clip is not None:  # clip at `clip` x the mean bin height and spread the excess evenly
        # mean bin height = hist.sum() / n; never let the limit fall below 1 pixel (tiny tiles)
        limit = max(clip * hist.sum() / n, 1.0)
        # total number of pixels sitting above the limit (scalar)
        excess = np.maximum(hist - limit, 0).sum()
        # cut tall bins to `limit`, then hand the removed pixels back equally to all n bins
        hist = np.minimum(hist, limit) + excess / n
    # cumulative distribution (n,), monotone increasing; dividing by the total maps it to [0, 1]
    cdf = np.cumsum(hist)
    return (cdf / max(cdf[-1], 1.0)).astype(np.float32)


def equalize_hist(gray: np.ndarray, n: int = 256, mask: np.ndarray | None = None) -> np.ndarray:
    """Global histogram equalisation: one mapping for the whole image (or for the pixels of `mask`).

    gray: (H, W) float in [0, 1]  ->  returns (H, W) float32 in [0, 1]
    """
    b = _quantize(gray, n)                     # (H, W) int
    if mask is None:
        return _lut(b.ravel(), n, None)[b]     # LUT (n,) indexed by b (H, W) -> (H, W)
    m, out = mask.astype(bool), gray.astype(np.float32).copy()
    if m.any():
        out[m] = _lut(b[m], n, None)[b[m]]
    return out


def clahe(gray: np.ndarray, tiles: tuple[int, int] = (8, 8), clip: float | None = 2.0, n: int = 256,
          mask: np.ndarray | None = None) -> np.ndarray:
    """Contrast-limited adaptive equalisation: one clipped mapping per tile, blended bilinearly
    between the four nearest tile centres so tile borders do not show.

    gray:  (H, W) float in [0, 1]
    tiles: (rows, cols) of the tile grid
    clip:  clip limit as a multiple of the mean bin height (None = no limit)
    mask:  tile histograms count only masked pixels; a tile without any uses the histogram of the whole mask
    returns: (H, W) float32 in [0, 1]
    """
    h, w = gray.shape
    b = _quantize(gray, n)                                              # (H, W) int
    # tile boundaries in pixels: ys has tiles[0]+1 entries, xs has tiles[1]+1
    ys, xs = np.linspace(0, h, tiles[0] + 1).astype(int), np.linspace(0, w, tiles[1] + 1).astype(int)
    m = np.ones(gray.shape, bool) if mask is None else mask.astype(bool)
    if not m.any():
        return gray.astype(np.float32).copy()

    def tile_lut(i, j):
        tile = np.s_[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
        return _lut(b[tile][m[tile]] if m[tile].any() else b[m], n, clip)

    # one LUT per tile -> luts has shape (tiles_y, tiles_x, n)
    luts = np.array([[tile_lut(i, j) for j in range(tiles[1])] for i in range(tiles[0])])

    def neighbours(size, edges):
        """For each pixel along one axis find the two nearest tile centres and the blend weight.

        size: H or W; edges: tile boundaries (tiles+1,)
        returns i0, i1 (size,) int tile indices and weight (size,) float32 in [0, 1]
        (weight 0 -> use tile i0 only, 1 -> use tile i1 only)
        """
        centres = (edges[:-1] + edges[1:]) / 2      # (tiles,) tile midpoints; each LUT is "exact" there
        pos = np.arange(size) + 0.5                 # (size,) pixel-centre coordinates
        # tile centre just before each pixel; clip handles pixels before the first centre
        i0 = np.clip(np.searchsorted(centres, pos) - 1, 0, len(centres) - 1)
        i1 = np.minimum(i0 + 1, len(centres) - 1)   # next centre; capped at the last tile
        # distance between the two centres (1.0 at the borders where i0 == i1, avoids divide-by-zero)
        gap = np.where(i1 > i0, centres[i1] - centres[i0], 1.0)
        # linear weight; clipping makes border pixels use the edge tile's LUT unchanged
        return i0, i1, np.clip((pos - centres[i0]) / gap, 0, 1).astype(np.float32)

    y0, y1, wy = neighbours(h, ys)                  # each (H,)
    x0, x1, wx = neighbours(w, xs)                  # each (W,)
    # make the y arrays columns (H, 1) so they broadcast against the x arrays (W,) into an (H, W) grid
    y0, y1, wy = y0[:, None], y1[:, None], wy[:, None]
    # luts[tile_row, tile_col, bin] -> (H, W); blend left/right tiles along x ...
    top = (1 - wx) * luts[y0, x0, b] + wx * luts[y0, x1, b]         # (H, W)
    bottom = (1 - wx) * luts[y1, x0, b] + wx * luts[y1, x1, b]      # (H, W)
    # ... then blend the top/bottom results along y (bilinear interpolation)
    return np.where(m, (1 - wy) * top + wy * bottom, gray).astype(np.float32)        # (H, W)


def gamma_correct(gray: np.ndarray, gamma: float, mask: np.ndarray | None = None) -> np.ndarray:
    """Power-law transform s = r**gamma on [0, 1]: gamma < 1 brightens dark regions, gamma > 1 darkens them.

    gray: (H, W) float  ->  returns (H, W) float32 in [0, 1]
    """
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    # clip first: a negative base with a fractional exponent would give NaN
    out = np.power(np.clip(gray, 0, 1).astype(np.float32), gamma).astype(np.float32)
    return out if mask is None else np.where(mask.astype(bool), out, gray).astype(np.float32)


if __name__ == "__main__":
    # Demo: uv run python -m core.enhance
    # Loads a real chest X-ray (tracked in the repo), runs each method, prints output
    # shapes/ranges and plots image + histogram for every method.
    from pathlib import Path

    import matplotlib.pyplot as plt
    from PIL import Image

    path = Path(__file__).resolve().parent.parent / "results/tb/dev/examples/original.png"
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0   # (H, W) float in [0, 1]

    outs = {
        "original": img,
        "equalize_hist": equalize_hist(img),
        "clahe (8x8, clip=2)": clahe(img, tiles=(8, 8), clip=2.0),
        "gamma (0.5)": gamma_correct(img, 0.5),
    }
    for name, o in outs.items():
        print(f"{name:22s} shape={o.shape} dtype={o.dtype} min={o.min():.3f} max={o.max():.3f}")
        assert o.shape == img.shape and 0 <= o.min() and o.max() <= 1

    fig, ax = plt.subplots(2, len(outs), figsize=(4 * len(outs), 6))
    for k, (name, o) in enumerate(outs.items()):
        ax[0, k].imshow(o, cmap="gray", vmin=0, vmax=1)       # fixed range so brightness is comparable
        ax[0, k].set_title(name)
        ax[0, k].axis("off")
        ax[1, k].hist(o.ravel(), bins=64, range=(0, 1))       # intensity histogram of the result
        ax[1, k].set_xlabel("intensity")
    plt.tight_layout()
    plt.show()
