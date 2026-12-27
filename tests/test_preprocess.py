import numpy as np
import pytest
from scipy import ndimage
from skimage.filters import unsharp_mask as sk_unsharp_mask

from core.preprocess import (
    bilateral_filter,
    gaussian_blur,
    median_filter,
    normalize_percentile,
    otsu_threshold,
    to_gray,
    unsharp_mask,
)

rng = np.random.default_rng(0)


def test_to_gray_rgb_rgba_and_gray():
    img = rng.random((8, 9, 4)).astype(np.float32)
    g = to_gray(img)
    np.testing.assert_allclose(g, 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2], atol=1e-6)
    assert g.dtype == np.float32
    np.testing.assert_array_equal(to_gray(g), g)


def test_normalize_percentile():
    out = normalize_percentile(np.arange(1000, dtype=np.float32))
    assert out.min() == 0.0 and out.max() == 1.0 and out.dtype == np.float32
    np.testing.assert_array_equal(normalize_percentile(np.full((4, 4), 7.0)), 0.0)


@pytest.mark.parametrize("sigma", [1.0, 2.5])
def test_gaussian_blur_matches_scipy(sigma):
    img = rng.random((30, 41)).astype(np.float32)
    ref = ndimage.gaussian_filter(img, sigma, mode="reflect", truncate=3.0)
    np.testing.assert_allclose(gaussian_blur(img, sigma), ref, atol=1e-5)



def test_otsu_splits_bimodal_data_and_handles_constant():
    g = np.clip(np.concatenate([np.full(500, 0.2), np.full(500, 0.8)]) + rng.normal(0, 0.02, 1000), 0, 1)
    assert 0.3 < otsu_threshold(g) < 0.7
    assert np.isfinite(otsu_threshold(np.zeros((5, 5))))


def test_normalize_percentile_with_mask_uses_only_masked_pixels():
    img = np.full((20, 20), 0.9, np.float32)  # bright background that would skew unmasked stretch
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    img[mask] = np.linspace(0.2, 0.4, mask.sum(), dtype=np.float32)
    out = normalize_percentile(img, lo=0.0, hi=100.0, mask=mask)
    np.testing.assert_allclose(out[mask].min(), 0.0, atol=1e-6)
    np.testing.assert_allclose(out[mask].max(), 1.0, atol=1e-6)
    np.testing.assert_array_equal(out[~mask], img[~mask])
    np.testing.assert_array_equal(normalize_percentile(img, mask=np.zeros_like(mask)), img)


@pytest.mark.parametrize("sigma,amount", [(1.0, 1.0), (2.0, 1.5)])
def test_unsharp_mask_matches_reference(sigma, amount):
    img = rng.random((32, 36)).astype(np.float32)
    ref_trunc3 = np.clip(img + amount * (img - ndimage.gaussian_filter(img, sigma, mode="reflect", truncate=3.0)), 0.0, 1.0)
    ref_sk = np.clip(sk_unsharp_mask(img, radius=sigma, amount=amount, preserve_range=True), 0.0, 1.0)
    out = unsharp_mask(img, sigma=sigma, amount=amount)
    np.testing.assert_allclose(out, ref_trunc3, atol=1e-5)
    np.testing.assert_allclose(out, ref_sk, atol=1e-3)


@pytest.mark.parametrize("size", [3, 5])
def test_median_filter_matches_scipy_and_removes_impulse_noise(size):
    img = rng.random((25, 31)).astype(np.float32)
    ref = ndimage.median_filter(img, size=size, mode="reflect")
    np.testing.assert_allclose(median_filter(img, size=size), ref, atol=1e-6)
    noisy = np.full((15, 15), 0.5, np.float32)
    noisy[7, 7] = 1.0
    assert median_filter(noisy, size=3)[7, 7] == 0.5
    with pytest.raises(ValueError):
        median_filter(img, size=4)


def test_unsharp_mask_sharpens_an_edge_and_keeps_flat_regions():
    img = np.full((20, 40), 0.3, np.float32)
    img[:, 20:] = 0.7
    out = unsharp_mask(img, sigma=2.0, amount=1.0)
    np.testing.assert_allclose(out[:, :5], 0.3, atol=1e-6)  # far from the edge: unchanged
    assert out[:, 19].mean() < 0.3 and out[:, 20].mean() > 0.7  # overshoot on both sides of the edge
    np.testing.assert_allclose(unsharp_mask(img, amount=0.0), img)


def test_bilateral_filter_smooths_flat_regions_but_keeps_edges():
    img = np.full((30, 40), 0.2, np.float32)
    img[:, 20:] = 0.8
    noisy = (img + rng.normal(0, 0.02, img.shape)).astype(np.float32)
    out = bilateral_filter(noisy, sigma_s=2.0, sigma_r=0.1)
    assert out[:, 3:15].std() < 0.5 * noisy[:, 3:15].std()  # noise reduced
    assert out[:, 19].mean() < 0.3 and out[:, 20].mean() > 0.7  # the step is not blurred
    gauss = gaussian_blur(noisy, 2.0)
    assert abs(out[:, 19].mean() - 0.2) < abs(gauss[:, 19].mean() - 0.2)


def test_bilateral_filter_with_huge_range_sigma_is_a_gaussian_blur():
    img = rng.random((25, 30)).astype(np.float32)
    ref = ndimage.gaussian_filter(img, 2.0, mode="reflect", truncate=2.0)
    np.testing.assert_allclose(bilateral_filter(img, 2.0, 1e6), ref, atol=1e-5)
