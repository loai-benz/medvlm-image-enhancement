"""Result tables of the cleaned MRI pipeline. Techniques are chosen on 66 people and reported on the other 100.

AUROC: how often a person with dementia gets a higher score than a person without (0.5 = guessing, 1 = perfect).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from core.preprocess import gaussian_blur
from dementia import prepare as P, segment, stats as S
from dementia.measure import MEASURES
from dementia.prepare import A, D

REPS = 10000
VERSIONS = tuple(P.ENHANCE)
B, C, E, F, G = (v for v in VERSIONS if v not in (A, D))

# MedGemma's best setups on the 66 people, and the same setups without enhancement: name -> (image version, question setup)
SETUPS = {"G3": (G, "mri"), "F9": (F, "mri9"), "D3": (D, "mri"), "A9": (A, "mri9"), "A3": (A, "mri"), "A0": (A, "short")}
SETUP_TESTS = {"1 enhancement, same setup": [("F9", "A9"), ("G3", "A3"), ("D3", "A3")],
               "2 against the basic setup": [("G3", "A0"), ("F9", "A0"), ("D3", "A0"), ("A9", "A0")]}


def _compare(y, a, b, w) -> dict:
    lo, hi = S.ci(S.boot_auroc(y, b, w) - S.boot_auroc(y, a, w))
    return {"value": S.auroc(y, b) - S.auroc(y, a), "ci_low": lo, "ci_high": hi, "p": S.paired_permutation(y, a, b)}


def _holm(rows: list[dict]) -> list[dict]:
    for r, h in zip(rows, S.holm([r["p"] for r in rows])):
        r["p_holm"] = h
    return rows


def _auroc(y, s, w) -> dict:
    lo, hi = S.ci(S.boot_auroc(y, s, w))
    return {"value": S.auroc(y, s), "ci_low": lo, "ci_high": hi}


def _at_cutoff(y, s, cut) -> dict:
    ok = (s > cut) == y
    lo, hi = S.ba_ci(ok, y)
    return {"value": float((ok[y].mean() + ok[~y].mean()) / 2), "ci_low": lo, "ci_high": hi, "found": f"{ok[y].sum()}/{y.sum()}", "cleared": f"{ok[~y].sum()}/{(~y).sum()}"}


def _own_answers(y, votes) -> dict:
    m = S.majority(y, votes)
    return {"value": m["ba"], "found": f"{m['tp']}/{y.sum()}", "cleared": f"{m['tn']}/{(~y).sum()}", "unreadable": f"{int(np.isnan(votes).sum())}/{votes.size}"}


def cutoff(y, s) -> float:
    """Halfway between the mean score of the two groups; set on the 66 people."""
    return float((s[y].mean() + s[~y].mean()) / 2)


def development(y: np.ndarray, scores: dict[str, np.ndarray]) -> list[dict]:
    """The six enhancements on the 66 people. Families for the Holm correction: main test; its two parts and their
    interaction; the three alternatives."""
    w = S.boot_weights(y, 5000)
    rows = [{"section": "AUROC", "what": v, **_auroc(y, scores[v], w)} for v in VERSIONS]
    change = lambda v: {"what": f"{v} - {A}", **_compare(y, scores[A], scores[v], w)}
    parts = ((A, 1), (B, -1), (C, -1), (D, 1))
    d = sum(k * S.boot_auroc(y, scores[v], w) for v, k in parts)
    both = {"what": "interaction D - B - C + A", "value": sum(k * S.auroc(y, scores[v]) for v, k in parts),
            "ci_low": S.ci(d)[0], "ci_high": S.ci(d)[1], "p": S.boot_p(d)}
    for name, family in (("main test", [change(D)]), ("parts of the main test", [change(B), change(C), both]), ("alternatives", [change(E), change(F), change(G)])):
        rows += [{"section": f"change, {name}", **r} for r in _holm(family)]
    return rows


def choose(y: np.ndarray, scores: dict[str, np.ndarray]) -> dict:
    """The enhancement with the highest AUROC on the 66 people, and a cut-off for every version."""
    auc = {v: S.auroc(y, s) for v, s in scores.items()}
    return {"auroc": auc, "pick": max((v for v in VERSIONS if v != A), key=auc.get), "cutoff": {v: cutoff(y, s) for v, s in scores.items()}}


def to_test(pick: str) -> list[str]:
    return list(dict.fromkeys((A, D, pick)))


def test_models(y: np.ndarray, picks: dict, scores: dict, votes: dict) -> list[dict]:
    """picks: model -> choose(...); scores: model -> version -> one value per person; votes: MedGemma's own answers."""
    w, names = S.boot_weights(y, REPS), {m: "1 main, MedGemma" if m == "medgemma" else "2 extension, other models" for m in picks}
    changes = [{"section": names[m], "model": m, "what": f"AUROC {v} - {A}" + (" (pick)" if v == p["pick"] else ""), **_compare(y, scores[m][A], scores[m][v], w)}
               for m, p in picks.items() for v in to_test(p["pick"])[1:]]
    rows = [r for name in dict.fromkeys(names.values()) for r in _holm([r for r in changes if r["section"] == name])]
    rows += [{"section": "3 AUROC", "model": m, "what": v, **_auroc(y, scores[m][v], w)} for m, p in picks.items() for v in to_test(p["pick"])]
    rows += [{"section": "4 cut-off set on the 66 people", "model": m, "what": f"balanced accuracy {v}", **_at_cutoff(y, scores[m][v], p["cutoff"][v])}
             for m, p in picks.items() for v in to_test(p["pick"])]
    return rows + [{"section": "5 MedGemma's own answers", "model": "medgemma", "what": f"balanced accuracy {v}", **_own_answers(y, x)} for v, x in votes.items()]


def test_setups(y_dev: np.ndarray, y: np.ndarray, dev: dict, test: dict, votes: dict) -> list[dict]:
    """MedGemma's best setups, with the MRI prompt and with nine slices, on the 100 test people."""
    w = S.boot_weights(y, REPS)
    rows = [r for name, pairs in SETUP_TESTS.items() for r in _holm([{"section": name, "what": f"{b} - {a}", **_compare(y, test[a], test[b], w)} for b, a in pairs])]
    rows += [{"section": "3 AUROC", "what": s, **_auroc(y, test[s], w), "development": S.auroc(y_dev, dev[s])} for s in SETUPS]
    rows += [{"section": "4 cut-off set on the 66 people, balanced accuracy", "what": s, **_at_cutoff(y, test[s], cutoff(y_dev, dev[s]))} for s in SETUPS]
    return rows + [{"section": "5 MedGemma's own answers, balanced accuracy", "what": s, **_own_answers(y, votes[s])} for s in SETUPS]


def measurements(y_dev: np.ndarray, y: np.ndarray, dev: list[dict], test: list[dict]) -> list[dict]:
    """The two simple measurements (dementia/measure.py) on both groups; the cut-off comes from the 66 people."""
    rows = []
    for group, yy, m in (("66 people", y_dev, dev), ("100 test people", y, test)):
        w = S.boot_weights(yy, REPS)
        rows += _holm([{"section": f"AUROC, {group}", "what": k, **_auroc(yy, v, w), "p": S.permutation_p(yy, v)} for k in MEASURES for v in [np.array([r[k] for r in m])]])
    for k in MEASURES:
        cut = S.best_threshold(y_dev, np.array([r[k] for r in dev]))
        ok = (np.array([r[k] for r in test]) > cut) == y
        for what, v, (lo, hi) in (("sensitivity", ok[y].mean(), S.wilson(ok[y])), ("specificity", ok[~y].mean(), S.wilson(ok[~y])), ("balanced accuracy", (ok[y].mean() + ok[~y].mean()) / 2, S.ba_ci(ok, y))):
            rows.append({"section": f"cut-off {cut:.4f}, 100 test people", "what": f"{what} {k}", "value": float(v), "ci_low": lo, "ci_high": hi})
    return rows


# ---------- did the images get clearer? ----------

def _quality(args) -> list[tuple[float, float]]:
    """(noise, contrast-to-noise) of every version of one slice, measured 3 mm inside the brain mask."""
    images, mask = args
    inner, out = segment.erode_n(mask, 6), []
    for im in images:
        f = im.astype(np.float32) / 255
        rest = f - gaussian_blur(f, 2.0)
        sd = float(np.median(np.abs(rest[inner])) * 1.4826)
        out.append((sd, float((np.percentile(f[inner], 75) - np.percentile(f[inner], 5)) / max(sd, 1e-4))))
    return out


def image_quality(split: str = "dev") -> list[dict]:
    ims, masks = np.stack([P.load_images(split, v) for v in VERSIONS], axis=2), P.load_images(split, "mask")
    jobs = zip(ims.reshape(-1, *ims.shape[2:]), masks.reshape(-1, *masks.shape[2:]))
    with ProcessPoolExecutor(6) as ex:
        q = np.array(list(ex.map(_quality, jobs, chunksize=8))).mean(0)
    return [{"version": v, "noise_sd": q[k, 0], "contrast_to_noise": q[k, 1]} for k, v in enumerate(VERSIONS)]
