"""Montgomery County chest X-ray set: images, TB labels, manual lung masks and the splits.
Shenzhen Hospital set: images and TB labels only (no lung masks), used once as an external test set."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = "data/montgomery"
MAX_SIDE = 1024  # images are loaded at <= 1024 px on the long side, which is also what the VLM sees
_DIR = "MontgomerySet"


@dataclass
class Case:
    id: str  # file stem, e.g. "MCUCXR_0243_1"
    image: np.ndarray  # float32 (H, W, 3) in [0, 1]
    tb: bool  # ground truth: file-name suffix _1 = TB, _0 = normal
    lung_mask: np.ndarray | None = None  # bool (2, H, W): expert masks of the patient's right and left lung


SPLIT_SEED = 0
SHENZHEN = "data/shenzhen/ChinaSet_AllFiles/CXR_png"


def _read_gray(path) -> np.ndarray:
    """(H, W) float32 in [0, 1], long side <= MAX_SIDE."""
    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        return np.asarray(im, np.float32) / 255.0


def shenzhen_files(root=SHENZHEN) -> list[Path]:
    files = sorted(Path(root).glob("CHNCXR_*_[01].png"))
    if not files:
        raise FileNotFoundError(f"no X-rays under {root} - run scripts/download_shenzhen.sh")
    return files


def montgomery_files(root=ROOT) -> list[Path]:
    """All 138, to read one at a time with load_shenzhen (same naming rule) when the radiologist masks are not needed."""
    return sorted(Path(root, _DIR, "CXR_png").glob("*.png"))


def load_shenzhen(path: Path) -> Case:
    """One X-ray at a time (all 662 would need ~8 GB); same naming rule as Montgomery: _1 = TB, _0 = normal."""
    return Case(path.stem, np.repeat(_read_gray(path)[..., None], 3, axis=-1), path.stem.endswith("_1"))


def dev_test_split(names: list[str], seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Stratified 50/50 split of all 138 X-rays: dev (40 normal, 29 TB) chooses techniques, test (40, 29) reports."""
    rng = np.random.default_rng(seed)
    dev = []
    for label in ("_0.png", "_1.png"):
        group = sorted(n for n in names if n.endswith(label))
        dev += [group[i] for i in sorted(rng.permutation(len(group))[: (len(group) + 1) // 2])]
    return sorted(dev), sorted(set(names) - set(dev))


def load(root=ROOT, split: str = "dev") -> list[Case]:
    """`dev` / `test` = the proposal's development and test halves (see dev_test_split).
    `tune` / `eval` serve only the optional automatic lung segmentation: the first 10 normal images, and the other 128."""
    base = Path(root) / _DIR
    names = sorted(p.name for p in (base / "CXR_png").glob("*.png"))
    if not names:
        raise FileNotFoundError(f"no X-rays under {base / 'CXR_png'} - run scripts/download_tb.sh")
    tune = [n for n in names if n.endswith("_0.png")][:10]  # tuning only checks segmentation: keep every TB case
    cases = []
    dev, test = dev_test_split(names)
    chosen = {"dev": dev, "test": test, "tune": tune, "eval": [n for n in names if n not in tune]}[split]
    for n in chosen:
        g = _read_gray(base / "CXR_png" / n)
        masks = []
        for side in ("rightMask", "leftMask"):
            with Image.open(base / "ManualMask" / side / n) as m:
                masks.append(np.asarray(m.convert("L").resize(g.shape[::-1], Image.NEAREST)) > 127)
        cases.append(Case(n[:-4], np.repeat(g[..., None], 3, axis=-1), n.endswith("_1.png"), np.stack(masks)))
    return cases
