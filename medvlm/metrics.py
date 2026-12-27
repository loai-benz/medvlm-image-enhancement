"""Evaluation: balanced accuracy (the proposal's "accuracy": the mean of sensitivity and specificity), plain
accuracy, bootstrap CIs, the exact McNemar test against the original images, and Dice for segmentation masks."""
import math

import numpy as np


def binary_metrics(truth: list[bool], pred: list[bool | None]) -> dict:
    """Unparsed answers count as wrong, so a model cannot gain by refusing."""
    t = np.asarray(truth, bool)
    correct = np.array([p is not None and p == y for y, p in zip(truth, pred)], bool)
    sens = float(correct[t].mean()) if t.any() else float("nan")
    spec = float(correct[~t].mean()) if (~t).any() else float("nan")
    return {
        "accuracy": float(correct.mean()) if len(correct) else float("nan"),
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2,
        "parsed": float(np.mean([p is not None for p in pred])) if pred else float("nan"),
        "n": len(truth),
    }


def bootstrap_ci(n: int, stat, reps: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of stat(indices) over resamples of the n cases."""
    rng = np.random.default_rng(seed)
    values = np.array([stat(rng.integers(0, n, n)) for _ in range(reps)], float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))


def auroc(truth, score) -> float:
    """Chance that a random positive scores above a random negative (ties count half)."""
    t, s = np.asarray(truth, bool), np.asarray(score, float)
    pos, neg = s[t][:, None], s[~t][None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean()) if pos.size and neg.size else float("nan")


def _two_sided_binomial(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


def mcnemar_exact(correct_a, correct_b) -> float:
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    return _two_sided_binomial(int((a & ~b).sum()), int((a ^ b).sum()))



def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)
