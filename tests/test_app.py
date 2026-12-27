import numpy as np
from PIL import Image

from medvlm import vlm
from tb.conditions import CONDITIONS


def test_app_shows_every_condition_with_a_fake_model(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: "Normal")
    monkeypatch.setenv("VLM_BACKEND", "fake")
    from app import run

    img = Image.fromarray((np.random.default_rng(0).random((300, 260)) * 255).astype(np.uint8))
    gallery, table = run(img, "m")
    assert [c for _, c in gallery] == list(CONDITIONS)
    assert "| original | Normal | Normal |" in table
    assert run(None, "m") == ([], "")
