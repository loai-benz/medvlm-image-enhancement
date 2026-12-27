"""A score for "Demented" from frozen MedGemma, read from the probability of the first word of its answer.

MedGemma answers "Non-demented" to almost everyone, so its words cannot rank people. The score can: log P(Demented) -
log P(Non-demented), averaged over both orders of the two labels and over the slices of a person. It needs the
word probabilities of a llama.cpp server (scripts/start_llama_server.sh); Ollama's own API is not enough.

Low-precision GPU arithmetic depends on how tokens are batched, so every image follows one fixed path: it is encoded
once ("cold" call), then the questions are asked in a fixed order with the image tokens reused.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import time
import urllib.request

import numpy as np
from PIL import Image

from dementia import prepare as P
from dementia.conditions import LABELS, QUESTION
from medvlm.vlm import parse_choice

URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:11435")
CACHE = P.CACHE / "answers"
FORWARD = QUESTION
REVERSED = QUESTION.replace("Demented or Non-demented", "Non-demented or Demented")
POS, NEG = ("D", " D"), ("Non", " Non")
SETUPS = {"short": 3, "mri": 3, "mri9": 9}  # short question; MRI prompt; MRI prompt with nine slices in one question

ROLE = "You are an expert neuroradiologist. This is an axial T1-weighted brain MRI slice."
ROLE_9 = "You are an expert neuroradiologist. These are 9 axial T1-weighted brain MRI slices from one person, in order from bottom to top."
_D = ("The image was denoised with an edge-preserving filter, and the brightness window was adjusted to increase the "
      "contrast between gray matter and white matter.")
SENTENCE = {  # the MRI prompt names the enhancement of the image
    "B_bilateral": "The image was denoised with an edge-preserving filter.",
    "C_window": "The brightness window was adjusted to increase the contrast between gray matter and white matter.",
    "D_bilateral_window": _D,
    "E_hist_eq": "The contrast was enhanced with histogram equalization inside the brain.",
    "F_bilateral_clahe": "The image was denoised with an edge-preserving filter, and the local contrast was enhanced with CLAHE.",
    "G_bilateral_window_blackhat": _D + " Small dark details were made darker.",
}


def questions(version: str, setup: str) -> list[tuple[str, str]]:
    """(name, question) in the order in which they are asked. The last pair is the one that is scored."""
    both = lambda name, *before: [(f"{name}|{o}", " ".join((*before, q))) for o, q in (("rev", REVERSED), ("fwd", FORWARD))]
    if setup == "short":
        return both("SHORT")
    role, sentence = (ROLE, SENTENCE.get(version)) if setup == "mri" else (ROLE_9, SENTENCE.get(version, "").replace("The image was", "The images were"))
    return both("ROLE", role) + (both("ROLE+SENTENCE", role, sentence) if sentence else [])


def png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.repeat(img[..., None], 3, axis=-1)).save(buf, format="PNG")
    return buf.getvalue()


def _post(path: str, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def identity() -> dict:
    """What the server says about itself; part of the cache key, so another model or build never reuses old answers."""
    with urllib.request.urlopen(URL + "/props", timeout=10) as r:
        p = json.loads(r.read())
    return {"model": os.path.basename(p["model_path"]), "build": p["build_info"], "n_ctx": p["default_generation_settings"]["n_ctx"],
            "chat_template": hashlib.sha256(p["chat_template"].encode()).hexdigest()[:16]}


def _ask(pngs: list[bytes], question: str, reuse: bool, max_tokens: int) -> dict:
    content = []
    for k, png in enumerate(pngs, 1):  # several slices in one question: each image is followed by its number
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}})
        if len(pngs) > 1:
            content.append({"type": "text", "text": f"SLICE {k}"})
    content.append({"type": "text", "text": question})
    c = _post("/v1/chat/completions", {
        "temperature": 0, "max_tokens": max_tokens, "logprobs": True, "top_logprobs": 50, "cache_prompt": reuse,
        "messages": [{"role": "user", "content": content}]})["choices"][0]
    top = {t["token"]: t["logprob"] for t in c["logprobs"]["content"][0]["top_logprobs"]}

    def lse(keys):
        v = [top[k] for k in keys if k in top]
        return math.log(sum(math.exp(x) for x in v)) if v else None

    pos, neg, text = lse(POS), lse(NEG), c["message"]["content"]
    return {"answer": text.strip(), "pred": parse_choice(text, LABELS), "log_odds": None if pos is None or neg is None else pos - neg}


def ask_all(images: list[np.ndarray], qs: list[tuple[str, str]], ident: dict, retries: int = 2) -> dict:
    """All questions about one image, or about several images shown together. One cache entry, so the path is always the same."""
    pngs = [png_bytes(x) for x in images]
    key = hashlib.sha256(json.dumps([ident, qs]).encode() + b"\0" + b"\0".join(pngs)).hexdigest()
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(retries + 1):
        try:
            _ask(pngs, FORWARD if len(pngs) == 1 else qs[1][1], False, 1)
            answers = {name: _ask(pngs, q, True, 8) for name, q in qs}
            break
        except OSError:  # includes a dropped connection
            if attempt == retries:
                raise
            time.sleep(2)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(answers))
    return answers


def score_group(split: str, version: str, setup: str = "short") -> tuple[np.ndarray, np.ndarray]:
    """(score, MedGemma's own answer) for every person and question; the answer is 1 = Demented, 0 = Non-demented, nan = unreadable."""
    ims, ident, qs = P.load_images(split, version, SETUPS[setup]), identity(), questions(version, setup)
    rev, fwd = qs[-2][0], qs[-1][0]
    num = lambda x: np.nan if x is None else float(x)
    out = []
    for i, person in enumerate(ims):
        groups = [list(person)] if setup == "mri9" else [[x] for x in person]
        a = [ask_all(g, qs, ident) for g in groups]
        out.append([[(num(r[fwd]["log_odds"]) + num(r[rev]["log_odds"])) / 2, num(r[fwd]["pred"])] for r in a])
        print(f"medgemma {split} {version} {setup} {i + 1}/{len(ims)}", flush=True)
    r = np.array(out)
    return r[..., 0], r[..., 1]
