import numpy as np
import pytest
from scipy import ndimage

from core.labeling import label


def same_partition(a, b) -> bool:
    fg = a > 0
    if not np.array_equal(fg, b > 0):
        return False
    pairs = set(zip(a[fg].tolist(), b[fg].tolist()))
    return len(pairs) == len(np.unique(a[fg])) == len(np.unique(b[fg]))


@pytest.mark.parametrize("seed", range(5))
def test_label_matches_scipy(seed):
    mask = np.random.default_rng(seed).random((40, 50)) > 0.55
    ours, n = label(mask)
    ref, n_ref = ndimage.label(mask, structure=np.ones((3, 3)))
    assert n == n_ref and same_partition(ours, ref)
    assert ours.dtype == np.int32 and set(np.unique(ours).tolist()) == set(range(n + 1))


def test_u_shape_is_merged_into_one_region():
    m = np.zeros((6, 7), bool)
    m[1:5, 1] = m[1:5, 5] = True
    m[4, 1:6] = True
    assert label(m)[1] == 1


def test_empty_mask():
    labels, n = label(np.zeros((4, 4), bool))
    assert n == 0 and not labels.any()
