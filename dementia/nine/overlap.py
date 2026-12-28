"""Which OASIS-2 people are already in OASIS-1? Image matching only; no diagnosis is read.

    uv run --with SimpleITK python -m dementia.nine.overlap
    uv run --with SimpleITK python -m dementia.nine.overlap recheck
    uv run --with SimpleITK python -m dementia.nine.overlap identical

IDs differ between the releases, so each OASIS-1 scan (slices 100-160) is lined up with OASIS-2 visits by rigid registration and
the fine detail (image minus a 6 mm blur) is correlated inside the head. Visits of the same OASIS-2 person are the known matches.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
import numpy as np
import SimpleITK as sitk
from PIL import Image

from dementia import data
from dementia.nine.cpu import resources
from dementia.nine import clinical, convert as C

OUT = Path("cache/oasis2/overlap")
O1, O2 = Path("data/oasis1_raw/scans"), Path("data/oasis2/scans")
STEP = 2.0  # mm
TOP = 5  # image-based candidates per scan, added to those with matching sex, age and head volume
AGE, HEAD = 6, 0.08  # years; relative head volume


def _image(slices: dict[int, np.ndarray], full: bool) -> sitk.Image:
    """Slices (left-right x front-back, any in-plane size) -> 2 mm volume in scanner millimetres."""
    ks = sorted(slices)
    small = np.stack([np.asarray(Image.fromarray(slices[k]).resize((128, 80), Image.BOX)) for k in ks])  # 2 mm x 2 mm
    small = small[: len(ks) // 2 * 2].reshape(-1, 2, 80, 128).mean(1)
    im = sitk.GetImageFromArray(small.astype(np.float32))
    im.SetSpacing((STEP, STEP, STEP))
    im.SetOrigin((1.0, 1.0, ks[0] + 0.5))
    return im


def from_raw(path: str, full: bool) -> sitk.Image:
    v = np.clip(C.load_raw(path), 0, None)
    ks = range(20, 256) if full else range(100, 161)
    return _image({k: v[:, k, :] * (255 / max(float(v[:, k, :].max()), 1e-6)) for k in ks}, full)


def from_jpg(paths: dict[int, Path]) -> sitk.Image:
    return _image({k: np.asarray(Image.open(paths[k]).convert("L"), np.float32) for k in range(100, 161)}, False)


def load(job) -> sitk.Image:
    kind, src, full = job
    return from_jpg(src) if kind == "jpg" else from_raw(src, full)


def head(im: sitk.Image) -> sitk.Image:
    return sitk.BinaryDilate(sitk.BinaryMorphologicalOpening(sitk.SmoothingRecursiveGaussian(im, 2.0) > 25, (1, 1, 1)), (1, 1, 1))


def register(fixed, moving, starts, its=60, rate=0.35):
    best = (9.0, None)
    fm = head(fixed)
    for t0 in starts:
        r = sitk.ImageRegistrationMethod()
        r.SetMetricAsCorrelation()
        r.SetMetricFixedMask(fm)
        r.SetMetricSamplingStrategy(r.REGULAR)
        r.SetMetricSamplingPercentage(rate)
        r.SetInterpolator(sitk.sitkLinear)
        r.SetOptimizerAsRegularStepGradientDescent(2.0, 0.02, its)
        r.SetOptimizerScalesFromPhysicalShift()
        r.SetShrinkFactorsPerLevel([2, 1])
        r.SetSmoothingSigmasPerLevel([3, 1])
        r.SetSmoothingSigmasAreSpecifiedInPhysicalUnits(True)
        r.SetInitialTransform(sitk.Euler3DTransform(t0), inPlace=False)
        try:
            t = sitk.Euler3DTransform(sitk.CompositeTransform(r.Execute(fixed, moving)).GetBackTransform())
        except RuntimeError:
            continue
        if r.GetMetricValue() < best[0]:
            best = (r.GetMetricValue(), t)
    return best


def detail(im: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(im) - sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(im, 6.0))


def similarity(fixed, moving, t) -> float:
    m = sitk.Resample(moving, fixed, t, sitk.sitkLinear, -1.0)
    inside = sitk.GetArrayFromImage(sitk.Resample(moving * 0 + 1, fixed, t, sitk.sitkNearestNeighbor, 0.0)) > 0
    k = inside & (sitk.GetArrayFromImage(head(fixed)) > 0)
    a, b = detail(fixed)[k], detail(m)[k]
    return float(np.corrcoef(a, b)[0, 1]) if k.sum() > 5000 else -1.0


_G: dict = {}


def _init(jobs, template_job):
    _G["jobs"], _G["template"] = jobs, load(template_job)


def to_template(name: str) -> tuple[str, tuple]:
    """Rough alignment at 4 mm using the whole picture (head outline included), from several heights and pitches."""
    im, tpl = (sitk.Shrink(sitk.SmoothingRecursiveGaussian(x, 2.5), (2, 2, 2)) for x in (load(_G["jobs"][name]), _G["template"]))
    best = (9.0, None)
    for dz in (-40, -20, 0, 20, 40):
        for pitch in (-0.2, 0.0, 0.2):
            r = sitk.ImageRegistrationMethod()
            r.SetMetricAsCorrelation()
            r.SetInterpolator(sitk.sitkLinear)
            r.SetOptimizerAsRegularStepGradientDescent(4.0, 0.1, 40)
            r.SetOptimizerScalesFromPhysicalShift()
            r.SetInitialTransform(euler((128.0, 80.0, 130.0), (0.0, pitch, 0.0, 0.0, 0.0, float(dz))), inPlace=False)
            try:
                t = sitk.Euler3DTransform(sitk.CompositeTransform(r.Execute(im, tpl)).GetBackTransform())
            except RuntimeError:
                continue
            if r.GetMetricValue() < best[0]:
                best = (r.GetMetricValue(), t)
    return name, (best[0], best[1].GetCenter(), best[1].GetParameters())


def euler(center, params) -> sitk.Euler3DTransform:
    t = sitk.Euler3DTransform()
    t.SetCenter(center)
    t.SetParameters(params)
    return t


def template_view(args) -> np.ndarray:
    """Detail image resampled to the template grid at 4 mm; NaN outside the scan."""
    name, (_, c, p) = args
    im, tpl = load(_G["jobs"][name]), _G["template"]
    grid = sitk.Shrink(tpl, (2, 2, 2))
    d = sitk.GetImageFromArray(detail(im))
    d.CopyInformation(im)
    d = sitk.SmoothingRecursiveGaussian(d, 1.5)
    out = sitk.GetArrayFromImage(sitk.Resample(d, grid, euler(c, p).GetInverse(), sitk.sitkLinear, -9999.0))
    return np.where(out < -999, np.nan, out).astype(np.float32).ravel()


def refine(args) -> tuple[str, str, float]:
    f, m, tf, tm = args
    fixed, moving = load(_G["jobs"][f]), load(_G["jobs"][m])
    # fixed point -> template -> moving point
    start = sitk.CompositeTransform([euler(*tm).GetInverse(), euler(*tf)])
    R = np.array(euler(*tm).GetInverse().GetMatrix()).reshape(3, 3) @ np.array(euler(*tf).GetMatrix()).reshape(3, 3)
    t = sitk.Euler3DTransform()
    ctr = (128.0, 80.0, 130.0)
    t.SetCenter(ctr)
    t.SetMatrix(R.ravel().tolist(), 1e-4)
    t.SetTranslation(tuple(np.array(start.TransformPoint(ctr)) - np.array(ctr)))
    _, t = register(fixed, moving, [t], its=60, rate=0.35)
    return f, m, similarity(fixed, moving, t) if t is not None else -1.0


def main() -> None:
    clin = data.load_clinical(data.ROOT / data.CLINICAL_CSV)
    idx = data.index_slices(data.ROOT / data.IMAGES_DIR)
    info = clinical.matching_fields()  # sex, age, head volume; no diagnosis
    visits = sorted(p.parent.parent.name for p in O2.glob("*/RAW/mpr-1.nifti.img"))
    people = sorted({v[:9] for v in visits})
    by = {p: [info[v] for v in visits if v.startswith(p)] for p in people}
    first = {p: min(v for v in visits if v.startswith(p)) for p in people}
    last = {p: max(v for v in visits if v.startswith(p)) for p in people}
    raw = lambda v, full: ("raw", str(O2 / v / "RAW/mpr-1.nifti.img"), full)
    one = {s: ("jpg", idx[s], False) for s in sorted(set(clin) & set(idx))}
    one |= {s: ("raw", str(O1 / f"{s}_MR1_mpr-1_anon.img"), False) for s in sorted(set(clin) - set(idx))}
    jobs = one | {v: raw(v, True) for v in {*first.values(), *last.values()}} | {f"slab:{v}": raw(v, False) for v in first.values()}
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(14, resources()[0]), initializer=_init, initargs=(jobs, raw(first[people[0]], True))) as ex:
        todo = [j for j in jobs if not j.startswith("slab:")]
        reg = dict(ex.map(to_template, todo, chunksize=2))
        print("roughly aligned", len(reg), flush=True)
        V = dict(zip(todo, ex.map(template_view, [(j, reg[j]) for j in todo], chunksize=4)))
        pairs = set()
        for s in one:
            a, r, c = V[s], clin[s], []
            for p in people:
                b = V[first[p]]
                k = np.isfinite(a) & np.isfinite(b)
                c.append((float(np.corrcoef(a[k], b[k])[0, 1]), p))
                ages, near = [x["age"] for x in by[p]], min(abs(r.etiv / x["etiv"] - 1) for x in by[p])
                if r.sex == by[p][0]["sex"] and min(ages) - AGE <= r.age <= max(ages) + AGE and near <= HEAD:
                    pairs.add((s, first[p]))
            pairs |= {(s, first[p]) for _, p in sorted(c)[::-1][:TOP]}
        work = [(s, v, reg[s][1:], reg[v][1:]) for s, v in sorted(pairs)]
        work += [(f"slab:{first[p]}", last[p], reg[first[p]][1:], reg[last[p]][1:]) for p in people]  # known matches
        print("pairs to refine", len(work), flush=True)
        res = []
        for i, x in enumerate(ex.map(refine, work, chunksize=8)):
            res.append(x)
            if i % 500 == 499:
                print(i + 1, flush=True)
    (OUT / "pairs.json").write_text(json.dumps(res))
    print("done", len(res))


def _start(tf, tm) -> sitk.Euler3DTransform:
    """Fixed scan -> template -> moving scan, as one rigid transform."""
    f, m, ctr = euler(*tf), euler(*tm).GetInverse(), (128.0, 80.0, 130.0)
    t = sitk.Euler3DTransform()
    t.SetCenter(ctr)
    t.SetMatrix((np.array(m.GetMatrix()).reshape(3, 3) @ np.array(f.GetMatrix()).reshape(3, 3)).ravel().tolist(), 1e-4)
    t.SetTranslation(tuple(np.array(m.TransformPoint(f.TransformPoint(ctr))) - np.array(ctr)))
    return t


def refine_many(args) -> tuple[str, str, float]:
    """As `refine`, from several starting positions; the highest similarity counts."""
    f, m, tf, tm = args
    fixed, moving, ctr = load(_G["jobs"][f]), load(_G["jobs"][m]), (128.0, 80.0, 130.0)
    starts = [_start(tf, tm)] + [euler(ctr, (0.0, a, 0.0, 0.0, 0.0, float(z))) for a, z in ((0, 0), (0, -20), (0, 20), (-0.2, 0), (0.2, 0), (0, -40), (0, 40))]
    best = -1.0
    for t0 in starts:
        _, t = register(fixed, moving, [t0], its=60, rate=0.35)
        best = max(best, similarity(fixed, moving, t) if t is not None else -1.0)
        if best > 0.8:
            break
    return f, m, best


def recheck(limit: float = 0.70, top: int = 10) -> None:
    """Second pass for people without a match: every OASIS-1 person of the same sex (no age or head-volume limit), then the closest
    `top` from several starting positions. Known repeat visits that scored low are repeated in the same way."""
    first_pass = json.loads((OUT / "pairs.json").read_text())
    clin = data.load_clinical(data.ROOT / data.CLINICAL_CSV)
    idx = data.index_slices(data.ROOT / data.IMAGES_DIR)
    info = clinical.matching_fields()
    visits = sorted(info)
    first = {v[:9]: v for v in reversed(visits)}
    hit = {m[:9] for f, m, r in first_pass if not f.startswith("slab:") and r > limit}
    left = [p for p in sorted(first) if p not in hit]
    low = [(f, m) for f, m, r in first_pass if f.startswith("slab:") and f[5:] != m and r <= limit]
    raw = lambda v, full: ("raw", str(O2 / v / "RAW/mpr-1.nifti.img"), full)
    one = {s: ("jpg", idx[s], False) if s in idx else ("raw", str(O1 / f"{s}_MR1_mpr-1_anon.img"), False) for s in sorted(clin)}
    jobs = one | {first[p]: raw(first[p], True) for p in left} | {f: raw(f[5:], False) for f, _ in low} | {m: raw(m, True) for _, m in low}
    print("people without a match", len(left), flush=True)
    with ProcessPoolExecutor(min(14, resources()[0]), initializer=_init, initargs=(jobs, raw(min(visits), True))) as ex:
        reg = dict(ex.map(to_template, list(jobs), chunksize=2))
        work = [(s, first[p], reg[s][1:], reg[first[p]][1:]) for p in left for s in one if clin[s].sex == info[first[p]]["sex"]]
        print("pairs", len(work), flush=True)
        res = list(ex.map(refine, work, chunksize=8))
        close = [x for p in left for x in sorted((r for r in res if r[1] == first[p]), key=lambda r: -r[2])[:top]]
        print("closest pairs, several starts", len(close), flush=True)
        many = list(ex.map(refine_many, [(f, m, reg[f][1:], reg[m][1:]) for f, m, _ in [*close, *((a, b, 0) for a, b in low)]], chunksize=2))
    (OUT / "pairs_recheck.json").write_text(json.dumps(res + many))
    print("done", flush=True)


def _coarse(job) -> np.ndarray:
    """Seven slices at about 4 mm, not lined up: only the very same scan session gives a high correlation."""
    kind, src, _ = job
    ks = range(102, 160, 8)
    if kind == "jpg":
        a = [np.asarray(Image.open(src[k]).convert("L"), np.float32) for k in ks]
    else:
        v = np.clip(C.load_raw(src), 0, None)
        a = [np.asarray(Image.fromarray(v[:, k, :]).resize((496, 248), Image.BILINEAR)) * (255 / max(float(v[:, k, :].max()), 1e-6)) for k in ks]
    x = np.stack([z.reshape(31, 8, 62, 8).mean((1, 3)) for z in a]).ravel()
    return (x - x.mean()) / np.linalg.norm(x - x.mean())


def identical() -> None:
    """Every visit of every OASIS-2 person against every OASIS-1 person: is it the same scan session?"""
    clin = data.load_clinical(data.ROOT / data.CLINICAL_CSV)
    idx = data.index_slices(data.ROOT / data.IMAGES_DIR)
    one, two = sorted(clin), sorted(clinical.matching_fields())
    with ProcessPoolExecutor(min(8, resources()[0])) as ex:
        a = np.stack(list(ex.map(_coarse, [("jpg", idx[s], 0) if s in idx else ("raw", O1 / f"{s}_MR1_mpr-1_anon.img", 0) for s in one], chunksize=8)))
        b = np.stack(list(ex.map(_coarse, [("raw", O2 / v / "RAW/mpr-1.nifti.img", 0) for v in two], chunksize=8)))
    r = b @ a.T
    (OUT / "identical.json").write_text(json.dumps([(one[int(k)], v, float(x[k])) for v, x, k in zip(two, r, r.argmax(1))]))
    print("visits", len(two), "above 0.90:", int((r.max(1) > 0.9).sum()))


if __name__ == "__main__":
    identical() if "identical" in sys.argv else recheck() if "recheck" in sys.argv else main()
