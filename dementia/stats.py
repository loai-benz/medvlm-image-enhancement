"""Statistics for the brain MRI part (NumPy). One value per person everywhere; slices are never counted as people."""
from __future__ import annotations

import numpy as np


def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks along the last axis (ties share the mean rank)."""
    x = np.atleast_2d(np.asarray(x, float))
    return ((x[..., :, None] > x[..., None, :]).sum(-1) + 0.5 * (x[..., :, None] == x[..., None, :]).sum(-1) + 0.5)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y, s = np.asarray(y, bool), np.asarray(s, float)
    p, n = s[y], s[~y]
    return float((p[:, None] > n).mean() + 0.5 * (p[:, None] == n).mean())


def _wins(y, s):
    p, n = np.asarray(s, float)[y], np.asarray(s, float)[~y]
    return (p[:, None] > n) + 0.5 * (p[:, None] == n)


def boot_weights(y: np.ndarray, reps: int = 5000, seed: int = 0):
    """Stratified bootstrap as counts per participant; the same draws are used for every condition (paired)."""
    rng = np.random.default_rng(seed)
    np_, nn = int(y.sum()), int((~y).sum())
    return rng.multinomial(np_, np.ones(np_) / np_, reps), rng.multinomial(nn, np.ones(nn) / nn, reps)


def boot_auroc(y: np.ndarray, s: np.ndarray, w) -> np.ndarray:
    W = _wins(y, s)
    return np.einsum("ri,ij,rj->r", w[0], W, w[1], optimize=True) / W.size


def ci(v: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


def boot_p(v: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'the statistic is zero'."""
    return float(min(1.0, 2 * min((v <= 0).mean() + 1 / len(v), (v >= 0).mean() + 1 / len(v))))


def paired_permutation(y: np.ndarray, a: np.ndarray, b: np.ndarray, reps: int = 10000, seed: int = 0) -> float:
    """p-value for equal AUROC: swap the two conditions' ranks within participants at random."""
    rng = np.random.default_rng(seed)
    ra, rb = ranks(a)[0], ranks(b)[0]
    obs = abs(auroc(y, rb) - auroc(y, ra))
    count = 0
    for chunk in range(0, reps, 1000):
        sw = rng.random((min(1000, reps - chunk), len(y))) < 0.5
        x, z = np.where(sw, rb, ra), np.where(sw, ra, rb)
        d = [_batch_auroc(y, m) for m in (x, z)]
        count += int((np.abs(d[1] - d[0]) >= obs - 1e-12).sum())
    return (count + 1) / (reps + 1)


def _batch_auroc(y, m):
    p, n = m[:, y], m[:, ~y]
    return (p[:, :, None] > n[:, None, :]).mean((1, 2)) + 0.5 * (p[:, :, None] == n[:, None, :]).mean((1, 2))


def holm(p: list[float]) -> list[float]:
    order, out, top = np.argsort(p), [0.0] * len(p), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(p) - k) * p[i]))
        out[i] = float(top)
    return out


def loo_residual(s: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Score minus its linear prediction from covariates, each person predicted from the others (no labels)."""
    X = np.column_stack([np.ones(len(s)), (X - X.mean(0)) / X.std(0)])
    H = X @ np.linalg.pinv(X)
    return (s - H @ s) / (1 - np.diag(H))


def majority(y: np.ndarray, votes: np.ndarray) -> dict:
    """Majority of each person's answers. votes: people x answers with 1 (demented), 0 (non-demented), nan (unreadable).
    An undecided person counts as wrong."""
    pos, neg = (votes == 1).sum(1), (votes == 0).sum(1)
    ok = ((pos > neg) == y) & (pos != neg)
    return {"tp": int(ok[y].sum()), "tn": int(ok[~y].sum()), "ba": float((ok[y].mean() + ok[~y].mean()) / 2)}


def permutation_p(y: np.ndarray, s: np.ndarray, reps: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for 'AUROC is 0.5': shuffle the diagnoses."""
    rng, r, n1 = np.random.default_rng(seed), ranks(s)[0], int(y.sum())
    to_auc = lambda rs: (rs - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    obs = abs(to_auc(r[y].sum()) - 0.5)
    sims = np.array([to_auc(r[rng.permutation(len(y))[:n1]].sum()) for _ in range(reps)])
    return float(((np.abs(sims - 0.5) >= obs - 1e-12).sum() + 1) / (reps + 1))


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Midpoint between neighbouring values with the highest balanced accuracy; the lowest one if several tie."""
    u = np.unique(s)
    t = (u[:-1] + u[1:]) / 2
    above = s[None] > t[:, None]
    return float(t[int(np.argmax((above[:, y].mean(1) + (~above[:, ~y]).mean(1)) / 2))])


def wilson(ok: np.ndarray) -> tuple[float, float]:
    """95% interval for a proportion; stays sensible at 0 and 1."""
    n, q, z = len(ok), ok.mean(), 1.959964
    mid, half = (q + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(mid - half), float(mid + half)


def boot_rate(ok: np.ndarray, seed: int, reps: int = 10000) -> np.ndarray:
    return np.random.default_rng(seed).binomial(len(ok), ok.mean(), reps) / len(ok)


def ba_ci(ok: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """95% interval of the balanced accuracy."""
    return ci((boot_rate(ok[y], 1) + boot_rate(ok[~y], 2)) / 2)
