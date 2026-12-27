import numpy as np
from PIL import Image

from medvlm import vlm
from scripts.check_unparsed import compare
from scripts.run_external import CONDITIONS, ba_difference, one_case
from tb import data


def test_shenzhen_labels_come_from_the_file_name_and_images_are_downscaled(tmp_path):
    for name in ("CHNCXR_0001_0.png", "CHNCXR_0327_1.png"):
        Image.fromarray(np.full((1500, 2048), 128, np.uint8)).save(tmp_path / name)
    cases = [data.load_shenzhen(p) for p in data.shenzhen_files(tmp_path)]
    assert [(c.id, c.tb) for c in cases] == [("CHNCXR_0001_0", False), ("CHNCXR_0327_1", True)]
    assert cases[0].image.shape == (750, 1024, 3) and cases[0].lung_mask is None


def test_a_failed_segmentation_keeps_the_x_ray_in_the_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: "Normal")
    rows = one_case(data.Case("blank", np.full((64, 64, 3), 0.5, np.float32), tb=False), backend="fake")
    assert [r["condition"] for r in rows] == list(CONDITIONS)
    assert not any(r["mask_ok"] for r in rows) and all(r["pred"] is False for r in rows)


def test_ba_difference_is_paired_by_x_ray():
    truth = [True] * 4 + [False] * 4
    rows = [{"case": i, "condition": "original", "truth": t, "pred": False} for i, t in enumerate(truth)]
    rows += [{"case": i, "condition": "x", "truth": t, "pred": t} for i, t in reversed(list(enumerate(truth)))]
    d, (lo, hi) = ba_difference(rows, "x")
    assert d == 0.5 and lo <= d <= hi


def test_unparsed_check_separates_echoes_from_changed_diagnoses():
    # The technique only turns the original's two unparsed TB answers into "TB"; nothing else changes.
    truth = [True, True, True, False]
    rows = [{"case": i, "condition": "original", "truth": t, "pred": p} for i, (t, p) in enumerate(zip(truth, [None, None, True, False]))]
    rows += [{"case": i, "condition": "x", "truth": t, "pred": t} for i, t in enumerate(truth)]
    got = {r["unparsed scored as"]: (r["n"], r["fixed"], r["broken"]) for r in compare(rows)}
    assert got == {"wrong (protocol)": (4, 2, 0), "TB": (4, 0, 0), "Normal": (4, 2, 0), "left out": (2, 0, 0)}
