"""Extra study on OASIS-2: do the dark areas of the brain grow faster in people with dementia? No model, no enhancement.

The archives are read once from start to end, so the 44 GB of raw scans never have to be unpacked. Every raw slice is
first turned into the same 8-bit image as the OASIS-1 JPG release, because the measurements were built on that.
"""
from __future__ import annotations

import csv
import io
import re
import struct
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
from PIL import Image

from dementia import measure as M, prepare as P, stats as S

ROOT = Path("data/oasis2")
TABLE = ROOT / "oasis_longitudinal_demographics.xlsx"
SCANS = [P.CACHE / "oasis2_scans_part1.csv", P.CACHE / "oasis2_scans_part2.csv"]
NAME = re.compile(r"(OAS2_\d{4}_MR\d+)/RAW/(mpr-\d)\.nifti\.(hdr|img)$")
SHAPE = (128, 256, 256)  # left-right (1.25 mm), up-down (1 mm), front-back (1 mm)
LR_SHIFT = 0.25  # voxels
MAIN = M.MEASURES
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REPS = 10000


# ---------- reading ----------

def clinical_table(path: Path = TABLE) -> list[dict[str, str]]:
    """The official OASIS-2 spreadsheet, one dictionary per visit."""
    with zipfile.ZipFile(path) as z:
        shared = ["".join(t.text or "" for t in s.findall(".//m:t", NS)) for s in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS)]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    out = []
    for r in sheet.findall(".//m:sheetData/m:row", NS):
        d = {}
        for c in r.findall("m:c", NS):
            v = c.find("m:v", NS)
            if v is not None:
                d["".join(x for x in c.attrib["r"] if x.isalpha())] = shared[int(v.text)] if c.attrib.get("t") == "s" else v.text
        if d:
            out.append(d)
    head = out[0]
    return [{head[k]: v for k, v in r.items() if k in head} for r in out[1:]]


def _weights(n_out: int, n_in: int, shift: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5 + shift, 0, n_in - 1)
    i = np.minimum(x.astype(int), n_in - 2)
    return i, 0.5 - 0.5 * np.cos(np.pi * (x - i))


def slice_jpg(a: np.ndarray) -> np.ndarray:
    """One raw axial slice (128 x 256) -> grey values 0-255 as in the OASIS-1 JPG release (248 x 496): divided by its own
    maximum, resized the way matplotlib does it (Hann weights, a quarter-voxel left-right shift), JPEG quality 75."""
    (y, fy), (x, fx) = _weights(248, 128, LR_SHIFT), _weights(496, 256, 0.0)
    r = a[y] * (1 - fy)[:, None] + a[y + 1] * fy[:, None]
    u = r[:, x] * (1 - fx) + r[:, x + 1] * fx
    buf = io.BytesIO()
    u8 = np.clip(np.floor(u / max(float(a.max()), 1e-6) * 256), 0, 255).astype(np.uint8)
    Image.fromarray(u8).convert("RGB").save(buf, "JPEG", quality=75)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"), np.float32)


def volume(header: bytes, body: bytes) -> np.ndarray:
    """Raw NIfTI pair (.hdr, .img) -> 61 x 496 x 496 uint8, slices 100-160, upright, as `prepare.load_volume` makes from JPGs."""
    e = ">" if struct.unpack(">i", header[:4])[0] == 348 else "<"
    dims, kind, size = struct.unpack(e + "3h", header[42:48]), struct.unpack(e + "h", header[70:72])[0], struct.unpack(e + "3f", header[80:92])
    if dims != SHAPE[::-1] or kind != 16 or not np.allclose(size, (1, 1, 1.25), atol=0.01):
        raise ValueError(f"unexpected scan format: {dims} {size} type {kind}")
    v = np.clip(np.frombuffer(body, e + "f4").reshape(SHAPE).astype(np.float32), 0, None)
    return np.stack([np.round(P.iso_square_upright(slice_jpg(v[:, k, :]) / 255.0) * 255).astype(np.uint8) for k in range(P.FIRST, P.LAST + 1)])


# ---------- measuring ----------

def _scan(args) -> dict:
    visit, scan, header, body, template, valid = args
    try:
        return {"visit": visit, "scan": scan, "status": "ok", **M.measure_volume(volume(header, body), template, valid)}
    except Exception as x:  # recorded; the scan is left out of its visit's mean, and a run of several hours goes on
        return {"visit": visit, "scan": scan, "status": f"failed: {type(x).__name__}: {x}"}


def measure(part: int, workers: int = 7) -> None:
    """Every scan in archive part 1 or 2. No diagnosis is read."""
    t = np.load(M.TEMPLATE)
    half: dict = {}
    rows, open_jobs = [], set()
    with ProcessPoolExecutor(workers) as ex, tarfile.open(ROOT / "raw" / f"OAS2_RAW_PART{part}.tar.gz", "r|gz") as tar:
        for m in tar:
            k = NAME.search(m.name)
            if not k:
                continue
            d = half.setdefault(k.group(1, 2), {})
            d[k.group(3)] = tar.extractfile(m).read()
            if len(d) < 2:
                continue
            half.pop(k.group(1, 2))
            while len(open_jobs) >= workers + 6:  # keeps memory use small
                done, open_jobs = wait(open_jobs, return_when=FIRST_COMPLETED)
                rows += [f.result() for f in done]
            open_jobs.add(ex.submit(_scan, (*k.group(1, 2), d["hdr"], d["img"], t["template"], t["valid"])))
        rows += [f.result() for f in open_jobs]
    if half:
        raise SystemExit(f"scans with a missing file: {len(half)}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(SCANS[part - 1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["visit"], r["scan"])))
    print("done", len(rows), "failed", sum(r["status"] != "ok" for r in rows))


# ---------- one value per person ----------

def slope(years: np.ndarray, v: np.ndarray) -> float:
    x = years - years.mean()
    return float((x * (v - v.mean())).sum() / (x * x).sum())


def per_person(scans: list[dict], table: list[dict]) -> tuple[list[dict], dict]:
    """Scans -> visit means -> first value, mean and yearly change per person. Also returns the scan noise."""
    info = {r["MRI ID"]: r for r in table}
    by: dict = {}
    for r in scans:
        if r["status"] == "ok":
            by.setdefault(r["visit"], []).append(r)
    people: dict = {}
    for v in sorted(by):
        people.setdefault(info[v]["Subject ID"], []).append(v)
    noise = {m: float(np.sqrt(np.mean([np.var([r[m] for r in rs], ddof=1) for rs in by.values() if len(rs) > 1]))) for m in MAIN}
    out = []
    for p, vs in sorted(people.items()):
        vs = sorted(vs, key=lambda v: float(info[v]["MR Delay"]))
        if len(vs) < 2:
            continue
        yrs = np.array([float(info[v]["MR Delay"]) for v in vs]) / 365.25
        first = info[vs[0]]
        d = {"person": p, "group": first["Group"], "visits": len(vs), "years": float(yrs[-1] - yrs[0]), "age": float(first["Age"]), "male": float(first["M/F"] == "M"), "etiv": float(first["eTIV"])}
        for m in MAIN:
            x = np.array([np.mean([r[m] for r in by[v]]) for v in vs])
            d |= {f"{m} first": float(x[0]), f"{m} mean": float(x.mean()), f"{m} change": slope(yrs, x)}
        b = np.array([float(info[v]["nWBV"]) for v in vs])
        out.append(d | {"nwbv change": slope(yrs, b)})
    return out, noise


def logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    A, b = np.column_stack([np.ones(len(X)), X]), np.zeros(X.shape[1] + 1)
    R = ridge * np.diag([0.0] + [1.0] * X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-A @ b))
        step = np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + R, A.T @ (y - p) - R @ b)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b


def left_out_scores(X: np.ndarray, y: np.ndarray, parts: int = 10, repeats: int = 20, seed: int = 0) -> np.ndarray:
    """Mean left-out log-odds per person. The parts depend only on y and the seed, so two models use the same ones."""
    rng, total = np.random.default_rng(seed), np.zeros(len(y))
    for _ in range(repeats):
        fold = np.zeros(len(y), int)
        for c in (True, False):
            i = rng.permutation(np.flatnonzero(y == c))
            fold[i] = np.arange(len(i)) % parts
        for k in range(parts):
            tr = fold != k
            mu, sd = X[tr].mean(0), X[tr].std(0)
            b = logistic((X[tr] - mu) / sd, y[tr].astype(float))
            total[~tr] += b[0] + (X[~tr] - mu) / sd @ b[1:]
    return total / repeats


# ---------- evaluation ----------

def results(people: list[dict], noise: dict) -> list[dict]:
    g = np.array([p["group"] for p in people])
    main = g != "Converted"
    col = lambda k: np.array([p[k] for p in people], float)
    y = g[main] == "Demented"
    w, out = S.boot_weights(y, REPS), []

    def au(section, name, s, test=False):
        lo, hi = S.ci(S.boot_auroc(y, s, w))
        out.append({"section": section, "what": name, "n": len(y), "n_demented": int(y.sum()), "value": S.auroc(y, s), "ci_low": lo, "ci_high": hi} | ({"p": S.permutation_p(y, s)} if test else {}))
        return out[-1]

    def holm(rs):
        for r, h in zip(rs, S.holm([r["p"] for r in rs])):
            r["p_holm"] = h

    holm([au("1 primary", f"AUROC yearly change, {m}", col(f"{m} change")[main], test=True) for m in MAIN])
    block = []
    for m in MAIN:
        first, mean, change = (col(f"{m} {k}")[main] for k in ("first", "mean", "change"))
        one, two = left_out_scores(first[:, None], y), left_out_scores(np.column_stack([first, change]), y)
        au("3 levels", f"AUROC first visit, {m}", first)
        au("3 levels", f"AUROC mean of all visits, {m}", mean)
        au("3 levels", f"AUROC first visit + yearly change (left-out people), {m}", two)
        for name, a, b in (("mean of all visits - first visit", first, mean), ("first visit + change - first visit", one, two)):
            d = S.boot_auroc(y, b, w) - S.boot_auroc(y, a, w)
            block.append({"section": "2 secondary", "what": f"{name}, {m}", "n": len(y), "n_demented": int(y.sum()), "value": S.auroc(y, b) - S.auroc(y, a), "ci_low": S.ci(d)[0], "ci_high": S.ci(d)[1], "p": S.paired_permutation(y, a, b)})
    holm(block)
    out += block
    rng = np.random.default_rng(0)
    for m in MAIN:
        c = col(f"{m} change")
        X = np.column_stack([col(k)[main] for k in ("age", "male", "etiv", f"{m} first", "years")])
        au("4 descriptive", f"AUROC yearly change adjusted, {m}", S.loo_residual(c[main], X))
        for name in ("Nondemented", "Demented", "Converted"):
            x = c[g == name] * 100
            if not len(x):
                continue
            bs = x[rng.integers(0, len(x), (REPS, len(x)))].mean(1)
            out.append({"section": "5 yearly change, percentage points", "what": f"{name}, {m}", "n": len(x), "value": float(x.mean()), "ci_low": S.ci(bs)[0], "ci_high": S.ci(bs)[1]})
        out.append({"section": "6 noise, percentage points", "what": f"SD between repeat scans of a visit, {m}", "n": len(people), "value": noise[m] * 100})
        out.append({"section": "6 noise, percentage points", "what": f"SD of yearly change between people, {m}", "n": len(people), "value": float(c.std(ddof=1) * 100)})
    au("4 descriptive", "AUROC yearly change, brain volume nWBV (faster loss = dementia)", -col("nwbv change")[main])
    au("4 descriptive", "AUROC follow-up time (longer = dementia)", col("years")[main])
    au("4 descriptive", "AUROC number of visits (more = dementia)", col("visits")[main])
    return sorted(out, key=lambda r: r["section"])


def read() -> list[dict]:
    return [r | {m: float(r[m]) for m in MAIN if r[m]} for f in SCANS for r in csv.DictReader(open(f))]


def evaluate() -> list[dict]:
    return results(*per_person(read(), clinical_table()))
