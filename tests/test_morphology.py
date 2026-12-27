import numpy as np
import pytest
from scipy import ndimage

from core.morphology import CROSS, SQUARE, dilate, disk, distance_transform, erode, fill_holes, opening


@pytest.mark.parametrize("se", [SQUARE, CROSS, disk(2), np.ones((1, 5), bool), np.ones((5, 3), bool)])
def test_erode_and_dilate_match_scipy(se):
    m = np.random.default_rng(1).random((30, 40)) > 0.4
    np.testing.assert_array_equal(erode(m, se), ndimage.binary_erosion(m, structure=se))
    np.testing.assert_array_equal(dilate(m, se), ndimage.binary_dilation(m, structure=se))


def test_opening_removes_specks_and_keeps_blocks():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    m[1, 1] = True
    out = opening(m, SQUARE)
    assert not out[1, 1] and out[5:15, 5:15].all()


def test_fill_holes_matches_scipy():
    yy, xx = np.mgrid[:40, :40]
    r = np.hypot(yy - 20, xx - 20)
    ring = (r <= 15) & (r >= 8)
    np.testing.assert_array_equal(fill_holes(ring), ndimage.binary_fill_holes(ring))


def test_distance_transform_matches_scipy_taxicab():
    m = ndimage.binary_dilation(np.random.default_rng(2).random((40, 50)) > 0.97, iterations=4)
    ours = distance_transform(m)
    assert ours.dtype == np.int32
    np.testing.assert_array_equal(ours, ndimage.distance_transform_cdt(m, metric="taxicab"))


def test_distance_transform_rejects_full_mask():
    with pytest.raises(ValueError):
        distance_transform(np.ones((5, 5), bool))
