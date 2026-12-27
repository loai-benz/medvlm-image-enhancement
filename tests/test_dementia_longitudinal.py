"""Change over time in OASIS-2: file conversion and calculations, on invented people."""
import struct

import numpy as np
import pytest

from dementia import longitudinal as L


def invented(n=40, faster=0.0, seed=0):
    rng, scans, table = np.random.default_rng(seed), [], []
    for i in range(n):
        ill, base = i % 2 == 0, rng.normal(0.2, 0.02)
        rate = 0.004 + faster * ill + rng.normal(0, 0.001)
        for k, years in enumerate((0, 1.5, 3.0)[: 2 + i % 2]):
            v = f"OAS2_9{i:03d}_MR{k + 1}"
            table.append({"MRI ID": v, "Subject ID": v[:9], "Group": "Demented" if ill else "Nondemented", "MR Delay": str(years * 365.25), "Age": str(65 + i % 20), "M/F": "FM"[i % 3 == 0], "eTIV": str(1400 + i), "nWBV": "0.75"})
            for s in range(3):
                x = base + rate * years + (s - 1) * 0.001
                scans.append({"visit": v, "scan": f"mpr-{s + 1}", "status": "ok", L.M.DARK: x, L.M.VENT: x / 2})
    return scans, table


def test_yearly_change_uses_real_time_and_averages_repeat_scans():
    scans, table = invented(4)
    people, noise = L.per_person(scans, table)
    assert len(people) == 4 and all(0 < p[f"{L.M.DARK} change"] < 0.01 for p in people)
    assert abs(noise[L.M.DARK] - 0.001) < 1e-9
    assert abs(L.slope(np.array([0.0, 2.0]), np.array([1.0, 2.0])) - 0.5) < 1e-12


def test_failed_scan_is_left_out_and_one_visit_people_are_dropped():
    scans, table = invented(2)
    for r in scans:
        if r["visit"] == "OAS2_9000_MR2":
            r["status"] = "failed: x"
    people, _ = L.per_person(scans, table)
    assert [p["person"] for p in people] == ["OAS2_9001"]


def test_faster_change_is_found_and_no_change_is_not():
    get = lambda f: next(r for r in L.results(*L.per_person(*invented(60, f))) if r["section"] == "1 primary")
    assert get(0.01)["value"] > 0.95 and get(0.01)["p_holm"] < 0.01
    assert get(0.0)["p_holm"] > 0.05


def test_left_out_scores_do_not_leak_on_noise():
    rng = np.random.default_rng(1)
    y = np.arange(80) % 2 == 0
    a = [L.S.auroc(y, L.left_out_scores(rng.normal(size=(80, 2)), y, repeats=2)) for _ in range(30)]
    assert 0.38 < np.mean(a) < 0.55


@pytest.fixture
def scan():
    a = np.zeros(L.SHAPE, np.float32)
    a[30:100, 60:200, 40:210] = 900
    a[50:60, 130, 60:80] = 3000  # bright block, off centre in every direction
    h = bytearray(348)
    struct.pack_into(">i", h, 0, 348)
    struct.pack_into(">5h", h, 40, 4, 256, 256, 128, 1)
    struct.pack_into(">h", h, 70, 16)
    struct.pack_into(">4f", h, 76, 0, 1, 1, 1.25)
    return a, h


def test_raw_slice_keeps_place_scale_and_own_maximum(scan):
    j = L.slice_jpg(scan[0][:, 130, :])
    assert j.shape == (248, 496) and j.max() > 240
    y, x = np.nonzero(j > 200)
    assert abs(y.mean() - 54.5 * 248 / 128) < 2 and abs(x.mean() - 69.5 * 496 / 256) < 2


def test_raw_scan_becomes_61_upright_slices_and_another_format_is_refused(scan):
    a, h = scan
    v = L.volume(bytes(h), a.astype(">f4").tobytes())
    assert v.shape == (61, 496, 496) and v.dtype == np.uint8
    assert (v[30] > 200).sum() > 0 and (v[29] > 254).sum() > 0  # slice 130 holds the block; every slice is scaled to its own maximum
    struct.pack_into(">f", h, 88, 2.0)
    with pytest.raises(ValueError):
        L.volume(bytes(h), a.astype(">f4").tobytes())
