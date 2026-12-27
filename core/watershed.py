"""Marker-controlled watershed (Lecture 9): flood a surface from labelled seeds.

Conventions: H, W = image height / width; label 0 = unlabelled / background.
"""
import heapq

import numpy as np


NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]  # (dy, dx), 8-connectivity


def watershed(surface: np.ndarray, markers: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Meyer's flooding: repeatedly take the lowest pixel on the front and give its unlabeled
    neighbours (inside the mask) the same label.

    surface: (H, W) float, the "relief" to flood (low = flooded first; e.g. -distance_transform)
    markers: (H, W) int, seed labels > 0, 0 elsewhere
    mask:    (H, W) bool, only these pixels may be labelled
    returns: (H, W) int32; every mask pixel reachable from a seed gets that seed's label, rest 0
    """
    h, w = surface.shape
    seeded = np.where(mask, markers, 0)       # drop seeds that lie outside the mask
    lab = seeded.astype(np.int32).tolist()    # nested lists: faster than NumPy scalars in the loop below
    surf = surface.tolist()
    msk = mask.tolist()
    ys, xs = np.nonzero(seeded)
    # priority queue of (surface height, tie-breaker, y, x): the lowest pixel is always processed first
    heap = [(surf[y][x], i, y, x) for i, (y, x) in enumerate(zip(ys.tolist(), xs.tolist()))]
    heapq.heapify(heap)
    counter = len(heap)  # unique, increasing tie-breaker -> equal heights are served first-in-first-out
    while heap:
        _, _, y, x = heapq.heappop(heap)
        current = lab[y][x]
        for dy, dx in NEIGHBORS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and msk[ny][nx] and lab[ny][nx] == 0:
                lab[ny][nx] = current                                   # claim the neighbour for this basin
                heapq.heappush(heap, (surf[ny][nx], counter, ny, nx))   # and let it flood onwards
                counter += 1
    return np.array(lab, dtype=np.int32)


if __name__ == "__main__":
    # Demo: uv run python -m core.watershed
    # Segments the two lung fields of a real chest X-ray: distance-transform peaks are the markers.
    from pathlib import Path

    import matplotlib.pyplot as plt
    from PIL import Image

    from core.labeling import label
    from core.morphology import disk, distance_transform, fill_holes, opening
    from core.preprocess import gaussian_blur

    path = Path(__file__).resolve().parent.parent / "results/tb/dev/examples/original.png"
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)[::4, ::4] / 255.0  # (H, W), 4x smaller

    dark = gaussian_blur(img, 1.5) < 0.4                       # lungs + black frame (Otsu is too high here)  (H, W) bool
    dark = fill_holes(opening(dark, disk(2)))
    comp, n = label(dark)
    border = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
    mask = dark & ~np.isin(comp, border)                       # drop components touching the frame -> lungs only

    dist = distance_transform(mask)                            # (H, W) int32
    markers, k = label(dist >= 0.4 * dist.max())               # one seed blob per lung centre
    result = watershed(-dist.astype(np.float32), markers, mask)  # flood from the markers over -distance

    print(f"mask {mask.shape}, {k} markers -> labels {np.unique(result[result > 0]).tolist()}, dtype={result.dtype}")
    part = label(mask)[0]
    assert ((result > 0) == (mask & np.isin(part, part[markers > 0]))).all()  # every part with a seed is fully labelled

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("input")
    ax[1].imshow(mask, cmap="gray"); ax[1].set_title("candidate mask")
    ax[2].imshow(dist, cmap="magma"); ax[2].set_title("distance transform")
    ax[3].imshow(img, cmap="gray")
    ax[3].imshow(np.ma.masked_equal(result, 0), cmap="tab10", alpha=0.6, vmin=1, vmax=10)
    ax[3].set_title(f"watershed ({k} markers)")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.show()
