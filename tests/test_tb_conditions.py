import numpy as np

from tb.conditions import CONDITIONS, CROPPED, FAMILIES, QUESTION, _square_lung_crop
from tb.data import Case


def test_every_condition_returns_an_rgb_image_of_the_same_size():
    rng = np.random.default_rng(0)
    image = np.repeat(rng.random((60, 50, 1)).astype(np.float32), 3, axis=-1)
    mask = np.zeros((2, 60, 50), bool)
    mask[0, 10:50, 5:20], mask[1, 10:50, 30:45] = True, True
    assert "original" in CONDITIONS
    for case in (Case("c", image, tb=True), Case("c", image, tb=True, lung_mask=mask)):
        for name, condition in CONDITIONS.items():
            img = condition(case)
            same = img.shape == case.image.shape
            assert (same if name not in CROPPED else img.ndim == 3 and img.shape[2] == 3), name
            assert img.dtype == np.float32, name
            assert 0 <= img.min() and img.max() <= 1, name
    assert CONDITIONS["original"](case) is case.image
    for name in ("hist_eq_lungs", "clahe_lungs", "unsharp_lungs"):  # outside the lungs nothing changes
        np.testing.assert_allclose(CONDITIONS[name](case)[~mask.any(0)], image[~mask.any(0)], atol=1e-6, err_msg=name)


def test_every_technique_is_in_exactly_one_family():
    listed = [c for f in FAMILIES.values() for c in f]
    assert sorted(listed) == sorted(set(CONDITIONS) - {"original"})


def test_question_matches_the_proposal():
    assert QUESTION == "Does this chest X-ray show signs of tuberculosis? Answer only: TB or Normal"


def test_crop_is_square_and_contains_both_lungs():
    image = np.repeat(np.random.default_rng(0).random((100, 80, 1)).astype(np.float32), 3, axis=-1)
    mask = np.zeros((2, 100, 80), bool)
    mask[0, 20:70, 10:35], mask[1, 25:75, 45:70] = True, True
    case = Case("c", image, tb=True, lung_mask=mask)
    img = CONDITIONS["crop_lungs"](case)
    assert img.shape[0] == img.shape[1] >= 60  # lungs span 55 rows x 60 cols, + margin
    assert img.shape[0] <= 80  # never larger than the image


def _lung_pixels_kept(g, m):
    """Crop a marker image (1 on lung pixels) and count the lung pixels that survive."""
    return _square_lung_crop(np.where(m, 1.0, 0.0).astype(np.float32), m).sum()


def test_crop_keeps_every_lung_pixel_including_the_last_row_and_wide_lungs():
    m = np.zeros((32, 32), bool)
    m[10:20, 1:3] = True  # thin mask: the last row used to be cut off
    assert _lung_pixels_kept(None, m) == m.sum()
    wide = np.zeros((84, 102), bool)  # landscape image whose lungs are wider than it is tall
    wide[5:80, 2:100] = True
    out = _square_lung_crop(np.ones((84, 102), np.float32), wide)
    assert out.shape[0] == out.shape[1] >= 98 and _lung_pixels_kept(None, wide) == wide.sum()
    single = np.zeros((10, 10), bool)
    single[4, 4] = True
    assert _square_lung_crop(np.ones((10, 10), np.float32), single).size > 0


def test_an_empty_lung_mask_falls_back_to_the_whole_image():
    case = Case("c", np.full((32, 32, 3), 0.5, np.float32), tb=False, lung_mask=np.zeros((2, 32, 32), bool))
    for name, condition in CONDITIONS.items():
        assert np.isfinite(condition(case)).all(), name
