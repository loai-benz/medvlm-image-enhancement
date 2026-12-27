import io

import numpy as np
import pytest
from PIL import Image

from medvlm import vlm


@pytest.fixture
def fake(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: calls.append(prompt) or "TB")
    return calls


def test_ask_vlm_calls_backend_once_then_uses_cache(fake, tmp_path):
    img = np.zeros((8, 8, 3), np.float32)
    assert vlm.ask_vlm(img, "q", backend="fake", model="m") == "TB"
    assert vlm.ask_vlm(img, "q", backend="fake", model="m") == "TB"
    assert len(fake) == 1 and len(list(tmp_path.glob("*.json"))) == 1
    vlm.ask_vlm(img, "another question", backend="fake", model="m")
    vlm.ask_vlm(img + 0.5, "q", backend="fake", model="m")  # a different image is a different cache entry
    assert len(fake) == 3


def test_ask_vlm_reads_backend_and_model_from_environment(fake, monkeypatch):
    monkeypatch.setenv("VLM_BACKEND", "fake")
    monkeypatch.setenv("VLM_MODEL", "m")
    assert vlm.ask_vlm(np.zeros((4, 4, 3), np.float32), "q") == "TB"


def test_unknown_backend_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path)
    with pytest.raises(ValueError):
        vlm.ask_vlm(np.zeros((4, 4, 3), np.float32), "q", backend="nope", model="m")


def test_llama_server_backend_registered_and_parses_openai_response(monkeypatch):
    assert "llama_server" in vlm.BACKENDS
    captured = {}

    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b'{"choices":[{"message":{"content":"  Demented  "}}]}'

    def fake_urlopen(req, timeout=600):
        captured["url"] = req.full_url
        captured["body"] = req.data.decode()
        return _FakeResp()

    monkeypatch.setattr(vlm.urllib.request, "urlopen", fake_urlopen)
    out = vlm.BACKENDS["llama_server"](b"PNG", "prompt text", "medgemma1.5:4b")
    assert out == "Demented"
    assert captured["url"].endswith("/v1/chat/completions")
    assert '"temperature": 0' in captured["body"] and "data:image/png;base64," in captured["body"]


def test_encode_png_downscales_large_images():
    png = vlm.encode_png(np.zeros((3000, 2000, 3), np.float32))
    assert max(Image.open(io.BytesIO(png)).size) == 1024


TB = {"TB": True, "Normal": False}
DEMENTIA = {"Demented": True, "Non-demented": False}


@pytest.mark.parametrize("text,expected", [
    ("TB", True), ("Normal.", False), ("**TB**", True), ("normal", False), ("TB, upper-lobe opacity", True),
    ("Tuberculosis", None), ("I cannot answer that.", None), ("", None), ("Possibly TB", None),
    ("TB or Normal", None), ("Normal or TB.", None), ("**TB** or **Normal**", None), ("TB.", True),
])
def test_parse_choice_tb(text, expected):
    assert vlm.parse_choice(text, TB) is expected


@pytest.mark.parametrize("text,expected", [
    ("Demented", True), ("Non-demented", False), ("non-demented.", False), ("Non demented", None),
])
def test_parse_choice_dementia_never_reads_non_demented_as_demented(text, expected):
    assert vlm.parse_choice(text, DEMENTIA) is expected
