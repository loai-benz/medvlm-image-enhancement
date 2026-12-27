"""Binary morphology (Lecture 7) built from shifted copies of the mask.

Conventions: H, W = mask height / width; masks are (H, W) bool, True = foreground;
se = structuring element, a small odd-sized 2-D bool array (True = part of the element).
"""
import numpy as np

from core.labeling import label

SQUARE = np.ones((3, 3), bool)                                 # 8-neighbourhood
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)      # 4-neighbourhood


def disk(radius: int) -> np.ndarray:
    """Disk-shaped structuring element: returns (2r+1, 2r+1) bool."""
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]  # (2r+1, 1) and (1, 2r+1)
    return x * x + y * y <= radius * radius                     # broadcast -> (2r+1, 2r+1)


def _shifts(mask: np.ndarray, se: np.ndarray, border: bool) -> list[np.ndarray]:
    """One copy of the mask per True entry of se, shifted by that entry's offset.

    border: value assumed outside the image (False = background, True = foreground).
    returns: list of len(se.sum()) arrays, each (H, W) bool
    """
    ry, rx = se.shape[0] // 2, se.shape[1] // 2
    h, w = mask.shape
    p = np.pad(mask.astype(bool), ((ry, ry), (rx, rx)), constant_values=border)  # (H+2ry, W+2rx)
    # slicing the padded array at offset (dy, dx) gives the mask shifted by (dy-ry, dx-rx)
    return [p[dy : dy + h, dx : dx + w] for dy, dx in zip(*np.nonzero(se))]


def erode(mask: np.ndarray, se: np.ndarray = SQUARE, border: bool = False) -> np.ndarray:
    """Erosion: a pixel stays only if the whole element fits inside the foreground. (H, W) bool."""
    return np.logical_and.reduce(_shifts(mask, se, border))


def dilate(mask: np.ndarray, se: np.ndarray = SQUARE) -> np.ndarray:
    """Dilation: a pixel is set if the (reflected) element touches any foreground. (H, W) bool."""
    return np.logical_or.reduce(_shifts(mask, se[::-1, ::-1], False))


def opening(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Erode then dilate: removes specks smaller than se, keeps the shape of what survives."""
    return dilate(erode(mask, se), se)


def closing(mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Dilate then erode: fills gaps and small holes narrower than se."""
    return erode(dilate(mask, se), se)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Background components that do not touch the image border are holes. Returns (H, W) bool."""
    bg, _ = label(~mask.astype(bool))  # label the background (H, W)
    # ids of every background component that touches the top, bottom, left or right edge
    border_ids = np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]]))
    # foreground + all background not on the border-id list (= enclosed holes)
    return ~np.isin(bg, border_ids[border_ids > 0])


def distance_transform(mask: np.ndarray) -> np.ndarray:
    """City-block distance to the nearest background pixel: a pixel's distance equals the number
    of successive cross-shaped erosions it survives (outside the image counts as foreground).

    returns: (H, W) int32; 0 on background, 1 on foreground pixels touching the background, ...
    """
    mask = mask.astype(bool)
    if mask.all():
        raise ValueError("mask has no background pixels")
    dist = np.zeros(mask.shape, np.int32)
    current = mask
    while current.any():
        dist += current                                  # every surviving pixel gains +1
        current = erode(current, CROSS, border=True)     # peel one layer
    return dist


if __name__ == "__main__":
    # Demo: uv run python -m core.morphology
    # Builds a lung-like mask from a real chest X-ray and applies every operation to it.
    from pathlib import Path

    import matplotlib.pyplot as plt
    from PIL import Image

    from core.preprocess import otsu_threshold

    path = Path(__file__).resolve().parent.parent / "results/tb/dev/examples/original.png"
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)[::4, ::4] / 255.0  # (H, W)
    mask = img < otsu_threshold(img)                  # dark pixels: lungs + noise + black borders

    se = disk(3)
    outs = {
        "mask": mask,
        "erode (disk 3)": erode(mask, se),
        "dilate (disk 3)": dilate(mask, se),
        "opening (disk 3)": opening(mask, se),
        "closing (disk 3)": closing(mask, se),
        "fill_holes": fill_holes(mask),
        "distance_transform": distance_transform(mask),
    }
    for name, o in outs.items():
        print(f"{name:20s} shape={o.shape} dtype={o.dtype} min={o.min()} max={o.max()}")
        assert o.shape == mask.shape
    assert erode(mask, se).sum() <= mask.sum() <= dilate(mask, se).sum()   # erosion shrinks, dilation grows

    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    for a, (name, o) in zip(ax.ravel(), outs.items()):
        a.imshow(o, cmap="magma" if o.dtype != bool else "gray")
        a.set_title(name)
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout()
    plt.show()
