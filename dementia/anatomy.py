"""Label-free matching of axial levels between participants (NumPy only).

The slices are 1 mm apart and, after the 1.25x correction, pixels are 0.5 mm. OASIS-1 raw scans are not aligned, so
the same slice number shows different anatomy in different people. We compare each participant's midsagittal profile
(front-back x up-down) with a group template and find the up-down shift with the highest normalised cross-correlation.
No diagnosis, age, sex or volume is used.
"""
from __future__ import annotations

import numpy as np

STEP_Y, STEP_Z = 4, 2  # sampling of the profile: 4 px = 2 mm front-back, 2 slices = 2 mm up-down
PAD_Z, PAD_Y = 22, 12  # largest shift searched: 44 mm up-down, 24 mm front-back
ANGLES = (-16, -12, -8, -4, 0, 4, 8, 12, 16)  # head pitch in degrees


def midsagittal(vol: np.ndarray, half_width: int = 6) -> np.ndarray:
    """(Z, Y, X) uint8 volume, x = left-right -> (Y, Z) midsagittal profile, 2 mm grid, brightness-normalised."""
    v = vol.astype(np.float32)
    cols = np.nonzero((v[::6] > 40).mean(axis=(0, 1)) > 0.05)[0]
    mid = int(round((cols[0] + cols[-1]) / 2))
    slab = v[:, :, mid - half_width : mid + half_width + 1].mean(axis=2)
    nz = slab.shape[0] // STEP_Z
    ny = slab.shape[1] // STEP_Y
    p = slab[: nz * STEP_Z, : ny * STEP_Y].reshape(nz, STEP_Z, ny, STEP_Y).mean(axis=(1, 3)).T
    return np.minimum(p / np.percentile(p, 90), 1.5).astype(np.float32)


def _rotate_shift(p: np.ndarray, shape: tuple[int, int], angle: float, dy: float, dz: float):
    """Sample p on a larger canvas after rotating about its centre and shifting. Returns (values, valid)."""
    H, W = shape
    y, z = np.mgrid[0:H, 0:W].astype(np.float32)
    cy, cz = (H - 1) / 2, (W - 1) / 2
    a = np.deg2rad(angle)
    yy, zz = y - cy - dy, z - cz - dz
    sy = np.cos(a) * yy + np.sin(a) * zz + (p.shape[0] - 1) / 2
    sz = -np.sin(a) * yy + np.cos(a) * zz + (p.shape[1] - 1) / 2
    ok = (sy >= 0) & (sy <= p.shape[0] - 1.001) & (sz >= 0) & (sz <= p.shape[1] - 1.001)
    y0, z0 = np.clip(sy.astype(int), 0, p.shape[0] - 2), np.clip(sz.astype(int), 0, p.shape[1] - 2)
    fy, fz = sy - y0, sz - z0
    v = (p[y0, z0] * (1 - fy) + p[y0 + 1, z0] * fy) * (1 - fz) + (p[y0, z0 + 1] * (1 - fy) + p[y0 + 1, z0 + 1] * fy) * fz
    return np.where(ok, v, 0).astype(np.float32), ok


def _masked_ncc(t: np.ndarray, tw: np.ndarray, m: np.ndarray, mw: np.ndarray, min_overlap: int) -> np.ndarray:
    """Normalised cross-correlation for every (dy, dz) shift, using only pixels valid in both images (FFT form)."""
    s = (t.shape[0] * 2, t.shape[1] * 2)
    F = lambda x: np.fft.rfft2(x, s)
    corr = lambda A, B: np.fft.irfft2(A * np.conj(B), s)
    Ft, Ftw, Ft2, Fm, Fmw, Fm2 = F(t * tw), F(tw), F(t * t * tw), F(m * mw), F(mw), F(m * m * mw)
    n = np.maximum(corr(Ftw, Fmw), 1e-3)
    st, sm = corr(Ft, Fmw), corr(Ftw, Fm)
    cov = corr(Ft, Fm) - st * sm / n
    var = np.maximum(corr(Ft2, Fmw) - st**2 / n, 1e-6) * np.maximum(corr(Ftw, Fm2) - sm**2 / n, 1e-6)
    return np.where(n >= min_overlap, cov / np.sqrt(var), -1.0)


def register(p: np.ndarray, t: np.ndarray, tw: np.ndarray, min_overlap: int = 900) -> tuple[float, int, int, float]:
    """Best (ncc, dy, dz, angle) that moves profile p onto the template canvas."""
    best = (-2.0, 0, 0, 0.0)
    for a in ANGLES:
        m, mw = _rotate_shift(p, t.shape, a, 0, 0)
        c = _masked_ncc(t, tw.astype(np.float32), m, mw.astype(np.float32), min_overlap)
        c = np.roll(c, (PAD_Y, PAD_Z), (0, 1))[: 2 * PAD_Y + 1, : 2 * PAD_Z + 1]
        i, j = np.unravel_index(int(np.argmax(c)), c.shape)
        if c[i, j] > best[0]:
            best = (float(c[i, j]), int(i - PAD_Y), int(j - PAD_Z), float(a))
    return best


def match_levels(profiles: list[np.ndarray], rounds: int = 5) -> dict:
    """Group registration. Returns per participant: shift of the midline level (slices), pitch and final correlation.

    `level_shift[i]` is such that slice s of participant i shows the template level s + level_shift[i] at the centre of
    the front-back axis.
    """
    n = len(profiles)
    shape = (profiles[0].shape[0] + 2 * PAD_Y, profiles[0].shape[1] + 2 * PAD_Z)

    def place(i, reg):
        return _rotate_shift(profiles[i], shape, reg[3], reg[1], reg[2])

    # start from the participant most similar to the others at zero shift (a label-free medoid)
    X = np.stack([(p - p.mean()) / p.std() for p in profiles]).reshape(n, -1)
    seed = int(np.argmax((X @ X.T).mean(1)))
    t, tw = place(seed, (1, 0, 0, 0.0))
    regs = []
    for _ in range(rounds):
        regs = [register(p, t, tw) for p in profiles]
        placed = [place(i, r) for i, r in enumerate(regs)]
        cnt = sum(o.astype(np.float32) for _, o in placed)
        t = np.where(cnt > 0, sum(v for v, _ in placed) / np.maximum(cnt, 1), 0).astype(np.float32)
        tw = cnt >= max(4, 0.1 * n)
    r = np.array(regs)
    return {"ncc": r[:, 0], "dy": r[:, 1], "level_shift": r[:, 2] * STEP_Z, "pitch": r[:, 3], "template": t,
            "template_valid": tw, "seed": seed}
