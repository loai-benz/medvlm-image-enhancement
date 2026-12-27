"""Draws the figures of the README and the guides from the result files (no model calls): docs/img/*.png

    uv run python -m scripts.make_figures
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from core.enhance import clahe
from core.preprocess import gaussian_blur, to_gray
from medvlm.metrics import binary_metrics
from tb import lungs

OUT = Path("docs/img")
GREEN, GREY, RED, INK = "#129C59", "#A7B2BB", "#D9574C", "#25313B"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": GREY})
TB_NAMES = {
    "smooth_clahe_mild_lungs": "Smoothing + mild lung CLAHE", "dim_outside": "Dim outside lungs", "lung_window": "Lung windowing",
    "smooth": "Gaussian smoothing", "clahe_lungs_blend": "CLAHE in lungs, 35% blend", "clahe_mild_lungs": "Mild CLAHE in lungs",
    "crop_clahe_mild": "Crop + mild CLAHE", "crop_lungs": "Crop to lungs", "crop_smooth": "Crop + smoothing", "bilateral": "Bilateral filter",
    "clahe_lungs": "CLAHE in lungs", "stretch": "Contrast stretch", "gamma_0.7": "Gamma 0.7 (brighter)", "gamma_1.5": "Gamma 1.5 (darker)",
    "median3": "Median filter", "unsharp": "Unsharp masking", "unsharp_lungs": "Unsharp in lungs", "hist_eq_lungs": "Histogram eq. in lungs",
    "hist_eq": "Histogram equalization", "crop_lung_window": "Crop + lung windowing", "clahe_soft_lungs": "Softer CLAHE in lungs",
    "clahe": "CLAHE", "lungs_only": "Lungs only, rest black"}


def rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tb_pipeline() -> None:
    """The confirmed technique, step by step (the lung mask here is the automatic one, as on Shenzhen)."""
    x = np.asarray(Image.open("results/tb/dev/examples/original.png").convert("RGB"), np.float32) / 255
    smooth = gaussian_blur(to_gray(x), 1.5)
    contrast = clahe(smooth, tiles=(4, 4), clip=1.25)
    mask = gaussian_blur(lungs.segment(x).any(axis=0).astype(np.float32), 8.0)
    steps = [("Original", to_gray(x)), ("1. Smooth\nGaussian, σ = 1.5", smooth), ("2. Local contrast\nCLAHE 4×4, clip 1.25", contrast),
             ("3. Lung mask\nwatershed, soft edge", mask), ("4. Blend\nhalf the contrast, lungs only", smooth + 0.5 * mask * (contrast - smooth))]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
    for ax, (title, im) in zip(axes, steps):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    save(fig, "tb_pipeline.png")


def tb_techniques() -> None:
    by = defaultdict(list)
    for r in rows("results/tb/dev/answers.csv"):
        by[r["condition"]].append((r["truth"] == "True", {"True": True, "False": False}.get(r["pred"])))
    ba = {c: binary_metrics(*zip(*v))["balanced_accuracy"] for c, v in by.items()}
    change = sorted(((100 * (ba[c] - ba["original"]), TB_NAMES[c]) for c in ba if c != "original"), key=lambda t: t[0])
    v = np.array([c for c, _ in change])
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.barh(range(len(v)), v, height=0.68, color=[GREEN if c > 0.05 else RED if c < -0.05 else GREY for c in v])
    for i, c in enumerate(v):
        text = f"{c:+.1f}".replace("-", "−") if abs(c) > 0.05 else "no change"
        ax.text(c + (0.12 if c > -0.05 else -0.12), i, text, va="center", ha="left" if c > -0.05 else "right", fontsize=9)
    ax.set_yticks(range(len(v)), [n for _, n in change])
    ax.tick_params(length=0)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-4.6, 6.8)
    ax.set_xlabel(f"Change in balanced accuracy, points (original image: {100 * ba['original']:.1f} %)")
    ax.set_title("23 techniques on the first 69 Montgomery X-rays, MedGemma 1.5", loc="left", fontsize=11, weight="bold")
    save(fig, "tb_techniques.png")


def dementia_choose_test() -> None:
    """MedGemma's AUROC on the 66 people used to choose and on the 100 test people."""
    dev = {r["what"]: float(r["value"]) for r in rows("results/dementia/choose_66.csv") if r["section"] == "AUROC"}
    test = {r["what"]: float(r["value"]) for r in rows("results/dementia/test_100_models.csv") if r["section"] == "3 AUROC" and r["model"] == "medgemma"}
    setups = {r["what"]: (float(r["development"]), float(r["value"])) for r in rows("results/dementia/test_100_setups.csv") if r["section"] == "3 AUROC"}
    short = {v: (dev[v], test[v]) for v in ("A_prepared", "D_bilateral_window", "F_bilateral_clahe")}
    groups = [("Short question, 3 slices", [("No enhancement", short["A_prepared"]), ("Bilateral + window (main test)", short["D_bilateral_window"]),
                                            ("Bilateral + CLAHE", short["F_bilateral_clahe"])]),
              ("MRI prompt, 3 slices", [("No enhancement", setups["A3"]), ("Bilateral + window", setups["D3"]),
                                        ("Bilateral + window + darker details", setups["G3"])]),
              ("MRI prompt, 9 slices together", [("No enhancement", setups["A9"]), ("Bilateral + CLAHE", setups["F9"])])]
    fig, ax = plt.subplots(figsize=(8, 5))
    y, ticks = 0.0, []
    for title, items in groups:
        ax.text(0.352, y - 0.75, title, weight="bold", fontsize=10, va="center")
        for name, (a, b) in items:
            ax.plot([a, b], [y, y], color=GREY, lw=2, zorder=1)
            ax.scatter(a, y, s=70, color="white", edgecolor=GREEN, linewidth=2, zorder=2)
            ax.scatter(b, y, s=70, color=GREEN, zorder=2)
            for value, other in ((a, b), (b, a)):
                ax.text(value + (0.008 if value > other else -0.008), y, f"{value:.3f}", va="center", ha="left" if value > other else "right", fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=1.5)
            ticks.append((y, name))
            y += 1
        y += 0.9
    ax.axvline(0.5, color=INK, lw=0.8, ls="--")
    ax.text(0.503, y - 0.95, "0.5 = guessing", fontsize=9, va="center")
    ax.scatter([], [], s=70, color="white", edgecolor=GREEN, linewidth=2, label="66 people, used to choose")
    ax.scatter([], [], s=70, color=GREEN, label="100 test people")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.09), ncol=2, frameon=False, fontsize=9)
    ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks])
    ax.tick_params(length=0)
    ax.set_ylim(y - 0.5, -1.2)
    ax.set_xlim(0.35, 0.72)
    ax.set_xlabel("AUROC")
    save(fig, "dementia_choose_test.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tb_pipeline()
    tb_techniques()
    dementia_choose_test()
