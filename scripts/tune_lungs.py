"""Grid-search the automatic lung-segmentation parameters on the 10 TUNING X-rays only (classical parameter
selection, not training). Score = mean Dice against the manual lung masks. `--evaluate` instead reports the Dice
of the current parameters on the 128 evaluation X-rays."""
import argparse
import itertools
from dataclasses import replace

import numpy as np

from tb import data, lungs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", action="store_true", help="Dice of the current parameters on the evaluation X-rays")
    if ap.parse_args().evaluate:
        cases = data.load(data.ROOT, "eval")
        dice = np.array([lungs.segmentation_dice(c, lungs.segment(c.image)) for c in cases])
        print(f"evaluation X-rays: {len(cases)}, mean Dice {dice.mean():.3f}, median {np.median(dice):.3f}, "
              f"failed {int((dice == 0).sum())}")
        return
    cases = data.load(data.ROOT, "tune")
    results = []
    for values in itertools.product(*lungs.PARAM_GRID.values()):
        p = replace(lungs.DEFAULT_PARAMS, **dict(zip(lungs.PARAM_GRID, values)))
        score = float(np.mean([lungs.segmentation_dice(c, lungs.segment(c.image, p)) for c in cases]))
        results.append((score, p))
        print(f"{score:.4f}  {p}")
    print("\nBest 5:")
    for score, p in sorted(results, key=lambda t: -t[0])[:5]:
        print(f"{score:.4f}  {p}")


if __name__ == "__main__":
    main()
