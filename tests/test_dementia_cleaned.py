"""The cleaned brain MRI pipeline, on invented images and scores."""
import math

import numpy as np
import pytest
from scipy import ndimage as nd
from scipy.stats import mannwhitneyu, rankdata
from skimage.morphology import convex_hull_image

from dementia import anatomy, evaluate as E, measure as M, medgemma, other_models, prepare as P, segment as G, stats as S


def phantom(shift=0, seed=0):
    """Head: bright scalp ring, dark skull, grey brain, two dark ventricles."""
    y, x = np.mgrid[0:496, 0:496].astype(float)
    r = np.hypot((y - 248) / 1.25, x - 248)
    img = np.zeros((496, 496))
    img[r < 160] = 0.8
    img[r < 148] = 0.13  # skull with some marrow signal, as in the real scans
    img[r < 138] = 0.42
    vent = (np.hypot((y - 235) / 2.5, x - 225) < 12) | (np.hypot((y - 235) / 2.5, x - 271) < 12)
    img[vent] = 0.05
    return np.clip(img + np.random.default_rng(seed).normal(0, 0.01, img.shape), 0, 1).astype(np.float32), r, vent


def test_convex_hull_matches_skimage():
    m = np.zeros((90, 80), bool)
    m[20:30, 10:25] = m[50:70, 40:60] = m[35:38, 70:72] = True
    assert (G.convex_hull(m) ^ convex_hull_image(m, offset_coordinates=False)).sum() <= 4


def test_brain_mask_and_ventricle_on_phantom():
    img, r, vent = phantom()
    m = G.intracranial_mask(img)
    brain = r < 138
    assert 2 * (m & brain).sum() / (m.sum() + brain.sum()) > 0.97
    assert m[vent].all()
    v = G.ventricle_candidate(img, m)
    assert 2 * (v & vent).sum() / (v.sum() + vent.sum()) > 0.9


def test_mask_keeps_both_halves_when_a_gap_splits_the_brain():
    img, r, _ = phantom()
    img[:, 243:253] = np.where(r[:, 243:253] < 138, 0.05, img[:, 243:253])
    m = G.intracranial_mask(img)
    assert m[248, 180] and m[248, 320]


def test_registration_recovers_known_shift():
    rng = np.random.default_rng(1)
    big = nd.gaussian_filter(rng.normal(size=(200, 90)), 4)
    big = (big - big.min()) / np.ptp(big)
    a, b = big[40:164, 30:60].astype(np.float32), big[40:164, 24:54].astype(np.float32)  # b starts 6 samples lower
    t, tw = anatomy._rotate_shift(a, (124 + 24, 30 + 44), 0, 0, 0)
    ncc, dy, dz, ang = anatomy.register(b, t, tw)
    assert (dy, dz, ang) == (0, -6, 0) and ncc > 0.99


def test_fixed_window_keeps_scale_and_enhancements_stay_in_range():
    img, _, _ = phantom()
    q = P.prepare(img)
    for c in P.ENHANCE:
        out = P.render(img, c, pre=q)
        assert out.shape == (400, 400) and out.dtype == np.uint8
    assert np.percentile(P.render(img, "A_prepared", pre=q)[P.cut_window(q["icv"], q["center"])], 75) / 255 == pytest.approx(0.70, abs=0.03)


def test_auroc_bootstrap_permutation_and_ranks():
    rng = np.random.default_rng(0)
    y = np.array([True] * 32 + [False] * 34)
    a = np.round(rng.normal(size=66) + 0.8 * y, 1)
    u = mannwhitneyu(a[y], a[~y]).statistic / (32 * 34)
    assert S.auroc(y, a) == pytest.approx(u)
    assert np.allclose(S.ranks(a)[0], rankdata(a))
    b = S.boot_auroc(y, a, S.boot_weights(y, 500))
    assert abs(b.mean() - u) < 0.01
    assert S.paired_permutation(y, a, a, 500) == 1.0
    assert S.paired_permutation(y, rng.normal(size=66), 4.0 * y + rng.normal(size=66), 1000) < 0.01


def test_holm_majority_and_threshold():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    y = np.array([True, True, False, False])
    v = np.array([[1, 1, 0], [1, 0, 0], [0, 0, np.nan], [np.nan, 1, 0]])
    m = S.majority(y, v)
    assert (m["tp"], m["tn"], m["ba"]) == (1, 1, 0.5)  # a tie counts as wrong
    assert S.best_threshold(np.array([0, 0, 1, 1], bool), np.array([1.0, 2.0, 3.0, 4.0])) == 2.5
    lo, hi = S.wilson(np.ones(49, bool))
    assert hi == pytest.approx(1, abs=1e-6) and 0.9 < lo < 0.95


def test_permutation_p_value_is_small_for_an_effect_and_uniform_without_one():
    rng = np.random.default_rng(0)
    y = np.arange(100) < 49
    s = y * 1.0 + rng.normal(size=100)
    assert S.permutation_p(y, s, 500) < 0.01
    ps = [S.permutation_p(rng.permutation(y), s, 200, seed=i) for i in range(300)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09


def test_left_right_correction_and_upright_turn():
    g = np.zeros((248, 496), np.float32)
    g[100:148, 400:480] = 1.0  # front of the head: right side of the stored slice
    u = P.iso_square_upright(g)
    y, x = np.nonzero(u > 0.5)
    assert u.shape == (496, 496) and y.max() < 100  # the front is up
    assert (np.ptp(x) + 1) / 48 == pytest.approx(1.25, abs=0.03) and np.ptp(y) + 1 == pytest.approx(80, abs=2)


def test_slices_stay_inside_the_scan_and_keep_their_spacing():
    assert P.three_slices(0) == [126, 134, 142] and P.three_slices(-30)[-1] == 160 and P.three_slices(40)[0] == 100
    assert P.nine_slices(0) == list(range(118, 151, 4)) and P.nine_slices(-30)[-1] == 160 and P.nine_slices(38)[0] == 100


def test_measurements_follow_the_size_of_the_dark_centre(monkeypatch):
    monkeypatch.setattr(anatomy, "midsagittal", lambda vol: vol)
    monkeypatch.setattr(anatomy, "register", lambda *_: (1.0, 0, 0, 0.0))  # same level; registration has its own test
    img, r, _ = phantom()
    y, x = np.mgrid[0:496, 0:496].astype(float)
    base = np.where(r < 138, 0.42, img)

    def measured(width):
        g = base.copy()
        for c in (225, 271):
            g[np.hypot((y - 235) / 2.5, x - c) < width] = 0.05
        return M.measure_volume(np.repeat(np.round(g * 255).astype(np.uint8)[None], 61, axis=0), None, None)

    a, b = measured(9), measured(14)
    assert a["level_shift"] == 0 and b[M.DARK] > 1.5 * a[M.DARK] > 0 and b[M.VENT] > 1.5 * a[M.VENT] > 0


def test_questions_differ_only_in_label_order_and_the_enhancement_sentence():
    assert set(medgemma.SENTENCE) == set(P.ENHANCE) - {P.A}
    for v in P.ENHANCE:
        for setup in medgemma.SETUPS:
            qs = medgemma.questions(v, setup)
            (rev, q_rev), (fwd, q_fwd) = qs[-2:]
            assert rev.endswith("|rev") and fwd.endswith("|fwd") and q_rev != q_fwd and sorted(q_rev.split()) == sorted(q_fwd.split())
            before = q_fwd.removesuffix(medgemma.FORWARD)
            assert (before == "") == (setup == "short")
            assert ("filter" in before or "equalization" in before or "window" in before) == (setup != "short" and v != P.A)
            assert not any(w in before.lower() for w in ("dement", "atroph", "ventric", "sulc"))


def test_request_layout_and_score(monkeypatch):
    """One image: image, question. Several: image, its number, ..., question last."""
    sent = []
    top = [{"token": "D", "logprob": -1.0}, {"token": "Non", "logprob": -0.5}]
    monkeypatch.setattr(medgemma, "_post", lambda path, body: sent.append(body["messages"][0]["content"]) or {
        "choices": [{"logprobs": {"content": [{"top_logprobs": top}]}, "message": {"content": "Non-demented"}}]})
    assert medgemma._ask([b"a"], "Q", False, 1) == {"answer": "Non-demented", "pred": False, "log_odds": -0.5}
    medgemma._ask([b"a", b"b"], "Q", False, 1)
    assert [c["type"] for c in sent[0]] == ["image_url", "text"] and sent[0][1]["text"] == "Q"
    assert [c.get("text", "IMG") for c in sent[1]] == ["IMG", "SLICE 1", "IMG", "SLICE 2", "Q"]
    assert sent[1][0]["image_url"]["url"].endswith("YQ==") and sent[1][2]["image_url"]["url"].endswith("Yg==")


def test_letters_follow_the_dementia_option():
    top = [{"token": "A", "logprob": math.log(.6)}, {"token": " B", "logprob": math.log(.3)}, {"token": "The", "logprob": math.log(.1)}]
    assert other_models.letters(top, "A") == pytest.approx(math.log(2)) and other_models.letters(top, "B") == pytest.approx(-math.log(2))
    with pytest.raises(ValueError):
        other_models.letters(top[:1], "A")
    assert "dementia" in other_models.TEXTS[True][0] and len(other_models.TEXTS[True]) == len(other_models.TEXTS[False])


def test_result_tables_use_the_right_versions_cutoffs_and_families():
    rng = np.random.default_rng(0)
    y_dev, y = np.r_[np.ones(32, bool), np.zeros(34, bool)], np.r_[np.ones(49, bool), np.zeros(51, bool)]
    weak, strong = y * .3 + rng.normal(size=100), y * 6. - 10 + rng.normal(size=100)

    dev = {v: rng.normal(size=66) for v in P.ENHANCE} | {E.F: y_dev * 6. - 10 + rng.normal(size=66)}
    chosen = E.choose(y_dev, dev)
    assert chosen["pick"] == E.F and E.to_test(E.F) == [P.A, P.D, E.F] and E.to_test(P.D) == [P.A, P.D]
    d = {r["what"]: r for r in E.development(y_dev, dev)}
    assert d[E.F]["value"] > .95 and d[f"{E.F} - {P.A}"]["p_holm"] < .01 and sum("p" in r for r in d.values()) == 7

    r = E.test_models(y, {"medgemma": chosen, "openclip": chosen | {"pick": P.D}}, {"medgemma": {P.A: weak, P.D: weak, E.F: strong}, "openclip": {P.A: weak, P.D: weak}},
                      {P.A: np.zeros((100, 3))})
    main = [x for x in r if x["section"].startswith("1")]
    assert len(main) == 2 and sum(x["section"].startswith("2") for x in r) == 1  # a pick that equals D is one comparison
    assert main[0]["value"] == 0 and main[1]["value"] > .2 and main[1]["p_holm"] < .01 and "(pick)" in main[1]["what"]
    own = [x for x in r if x["section"].startswith("5")][0]
    assert own["value"] == .5 and own["found"] == "0/49" and own["cleared"] == "51/51"
    assert next(x for x in r if x["what"] == f"balanced accuracy {E.F}")["value"] > .95

    for b, a in E.SETUP_TESTS["1 enhancement, same setup"]:  # each enhanced setup against the same setup without enhancement
        assert E.SETUPS[b][1] == E.SETUPS[a][1] and E.SETUPS[a][0] == P.A != E.SETUPS[b][0]
    sd, st = ({s: rng.normal(size=n) for s in E.SETUPS} for n in (66, 100))
    sd["F9"], st["F9"] = dev[E.F], strong
    by = {(x["section"][0], x["what"]): x for x in E.test_setups(y_dev, y, sd, st, {s: np.zeros((100, 1)) for s in E.SETUPS})}
    assert by["1", "F9 - A9"]["p_holm"] < .01 and by["4", "F9"]["value"] > .95 and by["5", "F9"]["found"] == "0/49"
