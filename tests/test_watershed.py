import numpy as np
from skimage.segmentation import watershed as sk_watershed

from core.morphology import distance_transform
from core.watershed import watershed


def test_watershed_splits_touching_discs_like_skimage():
    yy, xx = np.mgrid[:60, :90]
    m = (np.hypot(yy - 30, xx - 30) <= 18) | (np.hypot(yy - 30, xx - 58) <= 18)
    dist = distance_transform(m)
    markers = np.zeros(m.shape, np.int32)
    markers[30, 30], markers[30, 58] = 1, 2  # one seed in each disc
    ours = watershed(-dist.astype(np.float32), markers, m)
    ref = sk_watershed(-dist, markers, connectivity=2, mask=m)
    assert set(np.unique(ours).tolist()) == {0, 1, 2} and ours[30, 30] != ours[30, 58]
    assert (ours[~m] == 0).all() and (ours[m] > 0).all()
    assert (ours[m] == ref[m]).mean() > 0.95
