"""Grayscale conversion, contrast stretching, smoothing and thresholding (Lectures 3-5, 7).

Conventions: H, W = image height / width; "gray" is an (H, W) float array in [0, 1].
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)  # ITU-R BT.601 weights for R, G, B


def to_gray(img: np.ndarray) -> np.ndarray:
    """(H, W) or (H, W, 3/4) -> (H, W) float32. Already-gray input is only cast; colour uses the luma
    weights (an alpha channel, if present, is dropped)."""
    return img.astype(np.float32) if img.ndim == 2 else (img[..., :3] @ LUMA).astype(np.float32)


def normalize_percentile(img: np.ndarray, lo: float = 1.0, hi: float = 99.5,
                         mask: np.ndarray | None = None) -> np.ndarray:
    """Contrast stretch: the lo-th percentile maps to 0 and the hi-th to 1 (robust to outliers).

    img: (H, W) any range -> (H, W) float32 in [0, 1]; a constant image gives all zeros.
    With a mask, the percentiles come from its pixels and pixels outside it stay unchanged.
    """
    m = np.ones(img.shape, bool) if mask is None else mask.astype(bool)
    if not m.any():
        return img.astype(np.float32).copy()
    a, b = np.percentile(img[m], [lo, hi])  # the two cut-off intensities (scalars)
    out = np.zeros(img.shape, np.float32) if b <= a else np.clip((img - a) / (b - a), 0, 1)
    return np.where(m, out, img).astype(np.float32)


def gaussian_kernel1d(sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian, truncated at ~3 sigma: returns (2*radius+1,) float64 summing to 1."""
    radius = int(3 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)  # (2r+1,) offsets from the centre
    k = np.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def _convolve1d(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Convolve every row (axis=1) or column (axis=0) with a 1-D kernel, mirror-padded.

    img: (H, W); kernel: (K,) odd length -> returns (H, W) same size.
    """
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)  # pad only along the filtered axis
    # sliding_window_view adds a trailing axis of length K -> (H, W, K) or (H', W', K) view;
    # the matmul with the (flipped, because convolution) kernel sums each window.
    return sliding_window_view(np.pad(img, pad, mode="symmetric"), len(kernel), axis=axis) @ kernel[::-1]


def gaussian_blur(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing as two separable 1-D passes (columns, then rows). (H, W) -> (H, W) float32."""
    if sigma <= 0:
        return gray.astype(np.float32).copy()
    k = gaussian_kernel1d(sigma)
    return _convolve1d(_convolve1d(gray.astype(np.float64), k, 0), k, 1).astype(np.float32)


def otsu_threshold(gray: np.ndarray, bins: int = 256) -> float:
    """Threshold maximising the between-class variance (Lecture 7).

    gray: (H, W) float in [0, 1] -> scalar threshold in [0, 1] (pixels < t vs >= t form the two classes).
    """
    hist, edges = np.histogram(gray, bins=bins, range=(0.0, 1.0))  # hist (bins,), edges (bins+1,)
    p = hist / max(hist.sum(), 1)              # probability of each bin
    centers = (edges[:-1] + edges[1:]) / 2     # (bins,) bin mid-intensities
    w0 = np.cumsum(p)                          # weight (probability) of the class below each candidate cut
    w1 = 1 - w0                                # weight of the class above it
    mu = np.cumsum(p * centers)                # cumulative mean; mu[-1] is the global mean
    denom = w0 * w1
    # between-class variance for every candidate cut; 0 where one class is empty
    between = np.where(denom > 1e-12, (mu[-1] * w0 - mu) ** 2 / np.maximum(denom, 1e-12), 0.0)
    ties = np.flatnonzero(between >= between.max() * (1 - 1e-9))  # a gap between modes gives a plateau
    return float(edges[int(round(ties.mean())) + 1])  # take the middle of it


def unsharp_mask(gray: np.ndarray, sigma: float = 2.0, amount: float = 1.0) -> np.ndarray:
    """Sharpening (Lecture 4): add back `amount` x the detail removed by a Gaussian blur, clipped to [0, 1].

    (H, W) -> (H, W) float32. Larger sigma = coarser detail boosted; larger amount = stronger effect.
    """
    g = gray.astype(np.float32)
    return np.clip(g + amount * (g - gaussian_blur(g, sigma)), 0, 1).astype(np.float32)


def median_filter(gray: np.ndarray, size: int = 3) -> np.ndarray:
    """Median of each size x size neighbourhood (mirror padding): removes salt-and-pepper noise, keeps edges.

    (H, W) -> (H, W) float32; size must be odd.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError(f"median_filter size must be a positive odd integer, got {size}")
    r = size // 2
    # view of every window: (H, W, size, size); median over the last two axes -> (H, W)
    win = sliding_window_view(np.pad(gray.astype(np.float32), r, mode="symmetric"), (size, size))
    return np.median(win, axis=(-2, -1)).astype(np.float32)


def bilateral_filter(gray: np.ndarray, sigma_s: float = 1.5, sigma_r: float = 0.1) -> np.ndarray:
    """Edge-preserving smoothing (spatially varying filter, Lecture 5): each output pixel is the average of its
    neighbours weighted by spatial closeness (Gaussian, sigma_s px) and by intensity similarity (Gaussian,
    sigma_r), so flat regions are smoothed while edges, where neighbours differ in intensity, are kept.
    (H, W) float in [0, 1] -> (H, W) float32."""
    if sigma_s <= 0 or sigma_r <= 0:
        raise ValueError(f"sigma_s and sigma_r must be positive, got {sigma_s}, {sigma_r}")
    g = gray.astype(np.float32)
    r = int(2 * sigma_s + 0.5)
    h, w = g.shape
    p = np.pad(g, r, mode="symmetric")
    num, den = np.zeros((h, w)), np.zeros((h, w))
    for dy in range(-r, r + 1):  # loop over the (2r+1)^2 offsets; each step is one whole-image operation
        for dx in range(-r, r + 1):
            n = p[r + dy : r + dy + h, r + dx : r + dx + w]
            d = n - g
            weight = float(np.exp(-(dy * dy + dx * dx) * (1.0 / (2.0 * sigma_s * sigma_s)))) * np.exp(-(d * d) * (1.0 / (2.0 * sigma_r * sigma_r)))
            num += weight * n
            den += weight
    return (num / np.maximum(den, 1e-12)).astype(np.float32)


def gray_dilate(gray: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Grayscale morphological dilation: local maximum over structuring element `se`."""
    f = gray.astype(np.float32)
    ry, rx = se.shape[0] // 2, se.shape[1] // 2
    h, w = f.shape
    p = np.pad(f, ((ry, ry), (rx, rx)), mode="edge")
    shifts = [p[dy : dy + h, dx : dx + w] for dy, dx in zip(*np.nonzero(se[::-1, ::-1]))]
    return np.maximum.reduce(shifts).astype(np.float32)


def gray_erode(gray: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Grayscale morphological erosion: local minimum over structuring element `se`."""
    f = gray.astype(np.float32)
    ry, rx = se.shape[0] // 2, se.shape[1] // 2
    h, w = f.shape
    p = np.pad(f, ((ry, ry), (rx, rx)), mode="edge")
    shifts = [p[dy : dy + h, dx : dx + w] for dy, dx in zip(*np.nonzero(se))]
    return np.minimum.reduce(shifts).astype(np.float32)


def blackhat_gray(gray: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Grayscale morphological bottom-hat (black-hat): closing(f, se) - f (extracts dark grooves/sulci)."""
    f = gray.astype(np.float32)
    closed = gray_erode(gray_dilate(f, se), se)
    return np.clip(closed - f, 0.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    # Demo: uv run python -m core.preprocess
    # Runs every step on a real chest X-ray (salt-and-pepper noise is added to show the median filter).
    from pathlib import Path

    import matplotlib.pyplot as plt
    from PIL import Image

    path = Path(__file__).resolve().parent.parent / "results/tb/dev/examples/original.png"
    rgb = np.asarray(Image.open(path).convert("RGB"))                      # (H, W, 3) uint8
    gray = normalize_percentile(to_gray(rgb) / 255.0)                      # (H, W) float32 in [0, 1]

    rng = np.random.default_rng(0)
    noisy = gray.copy()
    hit = rng.random(gray.shape)
    noisy[hit < 0.02] = 0.0                                                # 2 % pepper
    noisy[hit > 0.98] = 1.0                                                # 2 % salt

    t = otsu_threshold(gray)
    outs = {
        "to_gray + normalize_percentile": gray,
        "gaussian_blur (sigma=3)": gaussian_blur(gray, 3),
        "unsharp_mask (sigma=3)": unsharp_mask(gray, 3, 1.5),
        "noisy input": noisy,
        "median_filter (size=3)": median_filter(noisy, 3),
        f"Otsu threshold = {t:.2f}": gray > t,
    }
    print(f"rgb {rgb.shape} {rgb.dtype} -> gray {gray.shape} {gray.dtype}")
    for name, o in outs.items():
        print(f"{name:32s} shape={o.shape} dtype={o.dtype} min={o.min():.3f} max={o.max():.3f}")
        assert o.shape == gray.shape
    # the median filter must be closer to the clean image than the noisy input is
    assert np.abs(outs["median_filter (size=3)"] - gray).mean() < np.abs(noisy - gray).mean()

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, (name, o) in zip(ax.ravel(), outs.items()):
        a.imshow(o, cmap="gray", vmin=0, vmax=1)
        a.set_title(name)
        a.axis("off")
    plt.tight_layout()
    plt.show()
