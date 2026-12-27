import numpy as np
import pytest
from skimage.exposure import adjust_gamma

from core.enhance import clahe, equalize_hist, gamma_correct

rng = np.random.default_rng(0)


def test_equalize_hist_flattens_histogram_and_keeps_order():
    img = rng.beta(2, 8, (64, 64)).astype(np.float32)  # skewed towards dark
    out = equalize_hist(img)
    hist, _ = np.histogram(out, bins=8, range=(0, 1))
    assert hist.min() > 0.7 * hist.mean()
    order = np.argsort(img.ravel())
    assert np.all(np.diff(out.ravel()[order]) >= 0)
    assert out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1


def test_clahe_one_tile_without_clip_is_global_equalisation():
    img = rng.random((40, 50)).astype(np.float32)
    np.testing.assert_allclose(clahe(img, tiles=(1, 1), clip=None), equalize_hist(img), atol=1e-6)


def test_clahe_boosts_local_contrast_more_than_global():
    img = np.zeros((64, 128), np.float32)
    img[:, :64] = 0.1 + 0.2 * rng.random((64, 64))  # low-contrast texture on the left
    img[:, 64:] = rng.random((64, 64))  # full-range texture on the right
    local, glob = clahe(img, tiles=(2, 4), clip=4.0), equalize_hist(img)
    assert local[:, :48].std() > 1.25 * glob[:, :48].std()
    assert local.shape == img.shape and 0 <= local.min() and local.max() <= 1


def test_clahe_constant_image_does_not_crash():
    out = clahe(np.full((30, 30), 0.4, np.float32))
    assert np.isfinite(out).all()


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
def test_gamma_correct_matches_skimage_and_supports_mask(gamma):
    img = rng.random((24, 28)).astype(np.float32)
    ref = adjust_gamma(img, gamma=gamma).astype(np.float32)
    np.testing.assert_allclose(gamma_correct(img, gamma), ref, atol=1e-6)
    mask = np.zeros((24, 28), bool)
    mask[4:16, 4:16] = True
    masked = gamma_correct(img, gamma, mask=mask)
    np.testing.assert_allclose(masked[mask], ref[mask], atol=1e-6)
    np.testing.assert_array_equal(masked[~mask], img[~mask])
    with pytest.raises(ValueError):
        gamma_correct(img, 0.0)


def test_equalize_hist_with_mask_ignores_outside_pixels():
    img = np.zeros((40, 40), np.float32)  # dark background would dominate unmasked histogram
    mask = np.zeros((40, 40), bool)
    mask[10:30, 10:30] = True
    img[mask] = rng.beta(2, 8, mask.sum()).astype(np.float32)
    out = equalize_hist(img, mask=mask)
    hist, _ = np.histogram(out[mask], bins=4, range=(0, 1))
    assert hist.min() > 0.6 * hist.mean()
    np.testing.assert_array_equal(out[~mask], img[~mask])
    np.testing.assert_array_equal(equalize_hist(img, mask=np.zeros_like(mask)), img)


def test_clahe_with_mask_restricts_statistics_and_output():
    img = np.zeros((64, 64), np.float32)
    mask = np.zeros((64, 64), bool)
    mask[16:48, 16:48] = True
    img[mask] = 0.2 + 0.15 * rng.random(mask.sum()).astype(np.float32)
    out = clahe(img, tiles=(4, 4), clip=2.0, mask=mask)
    assert out[mask].std() > 1.5 * img[mask].std()
    np.testing.assert_array_equal(out[~mask], img[~mask])
    np.testing.assert_array_equal(clahe(img, mask=np.zeros_like(mask)), img)
