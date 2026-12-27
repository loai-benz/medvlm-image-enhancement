import numpy as np
from PIL import Image

from medvlm import vlm
from tb.conditions import CONDITIONS, NAMES


def test_app_shows_every_condition_with_a_fake_model(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: "Normal")
    monkeypatch.setenv("VLM_BACKEND", "fake")
    from app import run

    img = Image.fromarray((np.random.default_rng(0).random((300, 260)) * 255).astype(np.uint8))
    gallery, table = run(img, "m")
    assert set(NAMES) == set(CONDITIONS) and len(gallery) == len(CONDITIONS)
    assert [c for _, c in gallery][:2] == ["Original", "Our best method"]
    top, others = table.split("<details>")
    assert "| Original | Normal |" in top and "(our best)" in top and top.count("Normal") == 2
    assert others.count("| Normal |") == len(CONDITIONS) - 2
    assert run(None, "m") == ([], "")
