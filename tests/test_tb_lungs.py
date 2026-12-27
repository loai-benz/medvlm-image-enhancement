import numpy as np
import pytest

from medvlm.metrics import dice
from tb import data, lungs
from tb.data import Case


def synthetic_cxr():
    h, w = 480, 400
    yy, xx = np.mgrid[:h, :w]
    g = np.full((h, w), 0.75, np.float32)  # the body fills the width, as in the Montgomery images
    g[(yy < 70) & (np.abs(xx - 200) > 60)] = 0.05  # air above the shoulders
    g[yy > 455] = 0.0  # black band under the film
    right = ((yy - 230) / 130) ** 2 + ((xx - 125) / 55) ** 2 <= 1  # patient's right lung = image left
    left = ((yy - 230) / 120) ** 2 + ((xx - 275) / 50) ** 2 <= 1
    g[right | left] = 0.25
    g = np.clip(g + np.random.default_rng(0).normal(0, 0.02, g.shape), 0, 1).astype(np.float32)
    return np.repeat(g[..., None], 3, axis=-1), right, left


def test_segments_both_lungs():
    img, right, left = synthetic_cxr()
    mask = lungs.segment(img)
    assert mask is not None and mask.shape == (2, 480, 400)
    assert dice(mask[0], right) > 0.85 and dice(mask[1], left) > 0.85
    assert lungs.segmentation_dice(Case("s", img, True, np.stack([right, left])), mask) > 0.85


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_blank_images_fail_and_score_zero(value):
    img = np.full((200, 200, 3), value, np.float32)
    assert lungs.segment(img) is None
    gt = np.zeros((2, 200, 200), bool)
    gt[0, 50:150, 20:90] = gt[1, 50:150, 110:180] = True
    assert lungs.segmentation_dice(Case("b", img, False, gt), None) == 0.0


@pytest.mark.slow
def test_dev_test_split_is_stratified_disjoint_and_fixed():
    names = [f"MCUCXR_{i:04d}_0.png" for i in range(80)] + [f"MCUCXR_{i:04d}_1.png" for i in range(80, 138)]
    dev, test = data.dev_test_split(names)
    assert len(dev) == len(test) == 69 and not set(dev) & set(test) and set(dev) | set(test) == set(names)
    assert sum(n.endswith("_1.png") for n in dev) == 29 and sum(n.endswith("_1.png") for n in test) == 29
    assert data.dev_test_split(names) == (dev, test)


def test_load_real_montgomery_splits():
    ev, tune = data.load(data.ROOT, "eval"), data.load(data.ROOT, "tune")
    assert len(ev) == 128 and len(tune) == 10 and sum(c.tb for c in ev) == 58
    assert not {c.id for c in ev} & {c.id for c in tune} and not any(c.tb for c in tune)
    assert ev[0].lung_mask.shape[1:] == ev[0].image.shape[:2] and max(ev[0].image.shape[:2]) == data.MAX_SIDE


@pytest.mark.slow
def test_crop_keeps_every_lung_pixel_on_the_real_x_rays():
    from tb.conditions import _lungs, _square_lung_crop
    for case in data.load(data.ROOT, "dev") + data.load(data.ROOT, "test"):
        m = _lungs(case)
        assert _square_lung_crop(m.astype(np.float32), m).sum() == m.sum(), case.id


def test_segment_finds_mid_grey_lungs_when_the_air_around_the_body_is_black():
    y, x = np.mgrid[:256, :256]
    img = np.zeros((256, 256), np.float32)  # black air
    img[:, 40:216] = 0.9  # body
    truth = [((y - 125) / 75) ** 2 + ((x - cx) / 30) ** 2 <= 1 for cx in (85, 171)]
    img[truth[0] | truth[1]] = 0.6  # lungs much closer to the body than to the air
    mask = lungs.segment(np.repeat(img[..., None], 3, axis=-1))
    assert mask is not None
    assert dice(mask[0], truth[0]) > 0.85 and dice(mask[1], truth[1]) > 0.85
