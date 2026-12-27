import numpy as np
import pytest

from dementia.brain_mask import segment_brain
from medvlm.metrics import dice


def _synthetic_brain_slice():
    """Synthetic 248x496 OASIS-like T1 axial slice: dark air, bright scalp ring, dark skull moat,
    medium-grey brain parenchyma, and dark interior ventricles."""
    h, w = 248, 496
    yy, xx = np.mgrid[:h, :w]
    cy, cx = h / 2, w / 2
    r_head = ((yy - cy) / 100) ** 2 + ((xx - cx) / 170) ** 2
    r_brain = ((yy - cy) / 80) ** 2 + ((xx - cx) / 138) ** 2
    vent_l = ((yy - (cy - 18)) / 14) ** 2 + ((xx - cx) / 38) ** 2 <= 1.0
    vent_r = ((yy - (cy + 18)) / 14) ** 2 + ((xx - cx) / 38) ** 2 <= 1.0

    g = np.zeros((h, w), np.float32)
    # Bright outer scalp ring
    scalp = (r_head <= 1.0) & (r_head >= 0.80)
    g[scalp] = 0.88
    # Dark skull / CSF moat sits between 0.64 and 0.80 (~0.08)
    g[(r_head < 0.80) & (r_brain > 1.0)] = 0.08
    # Brain parenchyma
    brain_gt = r_brain <= 1.0
    g[brain_gt] = 0.45
    # Dark CSF lateral ventricles INSIDE the brain (must remain included in brain mask!)
    g[vent_l | vent_r] = 0.07
    rng = np.random.default_rng(0)
    g = np.clip(g + rng.normal(0, 0.015, g.shape), 0.0, 1.0).astype(np.float32)
    rgb = np.repeat(g[..., None], 3, axis=-1)
    return rgb, brain_gt, scalp, (vent_l | vent_r)


def test_segment_brain_strips_scalp_and_preserves_interior_ventricles():
    rgb, brain_gt, scalp, ventricles = _synthetic_brain_slice()
    mask = segment_brain(rgb)
    assert mask.shape == rgb.shape[:2] and mask.dtype == bool
    assert dice(mask, brain_gt) > 0.85
    # Interior dark lateral ventricles MUST be retained inside the brain mask
    assert mask[ventricles].mean() > 0.95
    # Outer bright scalp ring should be mostly stripped
    assert mask[scalp].mean() < 0.10


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_segment_brain_handles_blank_images_without_crashing(value):
    img = np.full((80, 120, 3), value, np.float32)
    mask = segment_brain(img)
    assert mask.shape == (80, 120) and mask.dtype == bool
