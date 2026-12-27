"""Sequential region labeling (Lecture 8): first pass assigns provisional labels and records
equivalences in a union-find structure, second pass resolves them to compact ids 1..n.

Conventions: H, W = image height / width; label 0 is always background.
"""
import numpy as np


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label the 8-connected foreground components of a binary mask.

    mask: (H, W) bool/0-1 array, True = foreground
    returns: (labels, n)
        labels: (H, W) int32, 0 = background, 1..n = component ids (compact, no gaps)
        n:      number of components
    """
    h, w = mask.shape
    rows = mask.astype(bool).tolist()  # plain lists are much faster than NumPy scalars in loops
    labels = [[0] * w for _ in range(h)]  # (H, W) provisional labels, filled in the first pass
    parent = [0]  # union-find forest: parent[l] = parent label; index 0 is the background

    def find(a: int) -> int:
        """Root of the equivalence class of label a (with path halving)."""
        while parent[a] != a:
            parent[a] = parent[parent[a]]  # point to the grandparent: keeps the trees flat
            a = parent[a]
        return a

    # ---- first pass: raster scan, look only at already-visited neighbours (W, NW, N, NE) ----
    for y in range(h):
        row, lab = rows[y], labels[y]
        prev = labels[y - 1] if y > 0 else None
        for x in range(w):
            if not row[x]:
                continue
            neigh = []  # labels of the already-labelled neighbours
            if x > 0 and lab[x - 1]:
                neigh.append(lab[x - 1])  # west
            if prev is not None:
                for xx in (x - 1, x, x + 1):  # north-west, north, north-east
                    if 0 <= xx < w and prev[xx]:
                        neigh.append(prev[xx])
            if not neigh:  # no labelled neighbour: start a new component
                parent.append(len(parent))
                lab[x] = len(parent) - 1
                continue
            lab[x] = min(neigh)  # take the smallest neighbouring label
            root = find(lab[x])
            for n in neigh:  # every other neighbour label is now known to be the same component
                rn = find(n)
                if rn != root:
                    lo, hi = min(rn, root), max(rn, root)
                    parent[hi] = lo  # merge the classes, keep the smaller root
                    root = lo

    # ---- second pass: replace each provisional label by its root, renumbered 0..n ----
    roots = np.array([find(i) for i in range(len(parent))], dtype=np.int64)  # (num provisional labels,)
    _, compact = np.unique(roots, return_inverse=True)  # compact[l] = dense id of l's class (background stays 0)
    out = compact.reshape(-1)[np.array(labels, dtype=np.int64)].astype(np.int32)  # (H, W) lookup per pixel
    return out, int(compact.max())


if __name__ == "__main__":
    # Demo: uv run python -m core.labeling
    # Thresholds a real chest X-ray with Otsu and labels the connected components.
    from pathlib import Path

    import matplotlib.pyplot as plt
    from PIL import Image

    from core.preprocess import otsu_threshold

    path = Path(__file__).resolve().parent.parent / "results/tb/dev/examples/original.png"
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)[::4, ::4] / 255.0  # (H, W), 4x smaller (pure-Python loop)

    mask = img < otsu_threshold(img)          # dark pixels: lungs + black borders  (H, W) bool
    lab, n = label(mask)
    sizes = np.bincount(lab.ravel())[1:]      # pixels per component, ids 1..n
    print(f"mask {mask.shape}, labels {lab.shape} {lab.dtype}, {n} components, largest = {sizes.max()} px")
    assert lab.shape == mask.shape and lab.max() == n and (lab > 0).sum() == mask.sum()

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("input")
    ax[1].imshow(mask, cmap="gray"); ax[1].set_title("Otsu mask (dark = True)")
    ax[2].imshow(np.ma.masked_equal(lab, 0) % 20, cmap="tab20"); ax[2].set_title(f"{n} labelled components")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.show()
