import numpy as np

from dementia.conditions import CONDITION_FAMILY, CONDITIONS, LABELS, QUESTION


def test_every_dementia_condition_returns_float32_rgb_in_unit_range():
    rng = np.random.default_rng(0)
    img = np.repeat(rng.random((64, 96, 1)).astype(np.float32), 3, axis=-1)
    assert "original" in CONDITIONS
    for name, fn in CONDITIONS.items():
        out = fn(img)
        assert out.shape == img.shape and out.dtype == np.float32, name
        assert 0.0 <= out.min() and out.max() <= 1.0, name
    assert CONDITIONS["original"](img) is img


def test_point_operations_family_registered_and_distinct():
    expected_point = {"contrast_stretch", "hist_eq", "clahe", "gamma_bright", "gamma_dark"}
    assert expected_point.issubset(CONDITIONS)
    assert set(CONDITION_FAMILY) == set(CONDITIONS)
    assert CONDITION_FAMILY["original"] == "baseline"
    for name in expected_point:
        assert CONDITION_FAMILY[name] == "point"

    # Gamma bright (<1) increases mean intensity; gamma dark (>1) decreases it on mid-gray inputs
    mid = np.full((32, 48, 3), 0.4, np.float32)
    assert CONDITIONS["gamma_bright"](mid).mean() > mid.mean()
    assert CONDITIONS["gamma_dark"](mid).mean() < mid.mean()


def test_spatial_filtering_family_registered_and_behaves_physically():
    expected_spatial = {"gaussian_smooth", "median_smooth", "unsharp_mask"}
    assert expected_spatial.issubset(CONDITIONS)
    for name in expected_spatial:
        assert CONDITION_FAMILY[name] == "spatial"

    # High-frequency checkerboard: smoothing reduces std; unsharp_mask preserves/boosts contrast
    yy, xx = np.mgrid[:32, :32]
    checker = np.where((yy // 2 + xx // 2) % 2 == 0, 0.3, 0.7).astype(np.float32)
    rgb = np.repeat(checker[..., None], 3, axis=-1)
    assert CONDITIONS["gaussian_smooth"](rgb).std() < rgb.std()
    assert CONDITIONS["unsharp_mask"](rgb).std() >= rgb.std()


def test_binary_brain_masking_family_registered():
    expected_binary = {"brain_mask_only", "brain_stretch", "brain_hist_eq", "brain_clahe"}
    assert expected_binary.issubset(CONDITIONS)
    for name in expected_binary:
        assert CONDITION_FAMILY[name] == "binary"


def test_question_and_labels_exact_proposal_strings():
    assert QUESTION == "Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented"
    assert LABELS == {"Demented": True, "Non-demented": False}
