import numpy as np

from medvlm.metrics import auroc
from scripts.run_top_vlm import compare, prepare, to_input
from tb import data

CROP = {"do_center_crop": True, "crop_size": {"height": 378, "width": 378}, "size": {"shortest_edge": 378}, "resample": 3}
SQUARE = {"size": {"height": 448, "width": 448}, "resample": 2}


def test_auroc_counts_ranked_pairs():
    assert auroc([True, True, False, False], [0.9, 0.4, 0.4, 0.1]) == 0.875  # 3 pairs right, 1 tie
    assert auroc([True, False], [0.1, 0.9]) == 0.0


def test_input_follows_the_preprocessor_config():
    image = np.zeros((500, 1000, 3), np.float32)
    image[:, 250:750] = 1  # exactly the central square
    cropped, squeezed = to_input(image, CROP), to_input(image, SQUARE)
    assert cropped.shape == (378, 378) and cropped[:, 2:-2].min() > 250  # aspect ratio kept, sides cut off
    assert squeezed.shape == (448, 448) and squeezed[:, 0].max() == 0  # whole image kept


def test_every_condition_gives_a_model_input_even_without_a_lung_mask():
    case = data.Case("blank", np.full((64, 80, 3), 0.5, np.float32), tb=True)
    name, tb, images = prepare(case, CROP)
    assert (name, tb) == ("blank", True) and len(images) > 20
    assert {x.shape for x in images.values()} == {(378, 378)}


def test_compare_pairs_by_x_ray():
    truth = [True] * 10 + [False] * 10
    rows = [{"case": i, "condition": "original", "truth": t, "score": 0.5} for i, t in enumerate(truth)]
    rows += [{"case": i, "condition": "x", "truth": t, "score": float(t)} for i, t in reversed(list(enumerate(truth)))]
    d, (lo, hi) = compare(rows, "x")
    assert d == 0.5 and lo == hi == 0.5


def test_the_pick_comes_from_montgomery_and_a_gain_needs_a_ci_above_zero():
    from scripts.compare_top_vlm import pick, report
    truth = [True] * 30 + [False] * 30
    good, bad = [0.9] * 30 + [0.1] * 30, [0.9, 0.1] * 30
    rows = lambda **by: [{"case": i, "condition": c, "truth": t, "score": s}
                         for c, ss in by.items() for i, (t, s) in enumerate(zip(truth, ss))]
    montgomery = rows(original=bad, unsharp=good, smooth_clahe_mild_lungs=bad)
    shenzhen = rows(original=bad, unsharp=good, smooth_clahe_mild_lungs=bad)
    assert pick(montgomery) == "unsharp"
    text = report("chexficient", montgomery, shenzhen)
    assert "| unsharp | 1.000 | +0.500" in text
    assert text.count("| yes |") == 1 and text.count("| no |") == 1
