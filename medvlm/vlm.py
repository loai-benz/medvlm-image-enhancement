"""Ask a frozen vision-language model about an image (prompting only, no training) and parse its label answer.

The model runs locally through Ollama. Every answer is cached on disk (keyed by model, prompt and image), so a rerun
makes no new model calls and results are reproducible.
"""
import base64
import hashlib
import io
import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

CACHE_DIR = Path(os.environ.get("VLM_CACHE", "cache/vlm"))
DEFAULT_MODEL = "medgemma1.5:4b"
_SPECIAL_IMG_RE = re.compile(r"^(?:\s*<(?:start|end)_of_image>\s*)+", re.IGNORECASE)


def encode_png(image: np.ndarray, max_side: int = 1024) -> bytes:
    arr = image if image.dtype == np.uint8 else (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
    im = Image.fromarray(arr)
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _ask_ollama(png: bytes, prompt: str, model: str) -> str:
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate"
    body = {
        "model": model,
        "prompt": prompt,
        "images": [base64.b64encode(png).decode()],
        "stream": False,
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())["response"].strip()


def _ask_llama_server(png: bytes, prompt: str, model: str) -> str:
    """OpenAI-compatible llama.cpp server (e.g., Ollama's bundled llama-server with full GPU + mmproj offload)."""
    url = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:11435") + "/v1/chat/completions"
    b64 = base64.b64encode(png).decode()
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"].strip()


BACKENDS = {"ollama": _ask_ollama, "llama_server": _ask_llama_server}


def ask_vlm(image: np.ndarray, prompt: str, backend: str | None = None, model: str | None = None) -> str:
    backend = backend or os.environ.get("VLM_BACKEND", "ollama")
    if backend not in BACKENDS:
        raise ValueError(f"unknown VLM backend {backend!r}; choose one of {sorted(BACKENDS)}")
    model = model or os.environ.get("VLM_MODEL") or DEFAULT_MODEL
    png = encode_png(image)
    key = hashlib.sha256(b"\0".join([backend.encode(), model.encode(), prompt.encode(), png])).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())["answer"]
    answer = BACKENDS[backend](png, prompt, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"backend": backend, "model": model, "prompt": prompt, "answer": answer}))
    return answer


def parse_choice(text: str, choices: dict[str, bool]) -> bool | None:
    """The label the answer starts with, e.g. choices={"TB": True, "Normal": False}; case-insensitive.

    Defensively strips echoed Gemma image wrapper tags (`<start_of_image>`, `<end_of_image>`).
    Anything else (a refusal, a hedge, an unknown word) is None, so it counts as wrong in the metrics.
    Longer labels are tried first, so "Non-demented" is never read as "Demented". An echo of the options
    ("TB or Normal") is not an answer.
    """
    cleaned = _SPECIAL_IMG_RE.sub("", text.strip())
    t = cleaned.strip().lstrip("*_`\"' ").lower()
    for label in sorted(choices, key=len, reverse=True):
        if re.match(rf"{re.escape(label.lower())}(?![\w-])(?![*_`\"']*\s+or\b)", t):
            return choices[label]
    return None
