"""The same images scored by three other frozen models: Qwen2.5-VL (answers in words), OpenCLIP and BiomedCLIP (compare
the image with text descriptions). See docs/dementia.md for how to start each one."""
from __future__ import annotations

import base64
import json
import math
import os
import urllib.request

import numpy as np

from dementia import prepare as P
from dementia.medgemma import png_bytes

QWEN_URL = os.environ.get("QWEN_SERVER_URL", "http://127.0.0.1:11436")
CLIP = {"openclip": ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "1a25a446712b"),
        "biomedclip": ("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "9f341de24bfb")}
MODELS = ("qwen", *CLIP)
TEXTS = {True: ["an axial brain MRI of a patient with dementia", "a brain MRI showing signs of dementia", "a T1-weighted brain MRI with brain atrophy and enlarged ventricles",
                "a brain MRI consistent with Alzheimer's disease"],
         False: ["an axial brain MRI of a healthy older adult", "a brain MRI showing no signs of dementia", "a T1-weighted brain MRI with normal brain volume and normal ventricles",
                 "a normal brain MRI"]}


def letters(top: list[dict], positive: str) -> float:
    """log P(dementia letter) - log P(other letter), from the most likely first tokens."""
    p = {"A": 0.0, "B": 0.0}
    for t in top:
        k = t["token"].strip()
        if k in p:
            p[k] += math.exp(t["logprob"])
    if not all(p.values()):
        raise ValueError("one of the two letters is not among the listed tokens")
    return (1 if positive == "A" else -1) * (math.log(p["A"]) - math.log(p["B"]))


def qwen():
    def ask(png: str, first: str, second: str, reuse: bool) -> list[dict]:
        q = f"Does this brain MRI show signs of dementia?\nA. {first}\nB. {second}\nAnswer with one letter."
        body = {"temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 50, "cache_prompt": reuse, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}, {"type": "text", "text": q}]}]}
        req = urllib.request.Request(QWEN_URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["logprobs"]["content"][0]["top_logprobs"]

    def score(img: np.ndarray) -> float:
        png = base64.b64encode(png_bytes(img)).decode()
        return (letters(ask(png, "Demented", "Non-demented", False), "A") + letters(ask(png, "Non-demented", "Demented", True), "B")) / 2
    return score


def _load_clip(name, device):
    import open_clip
    import torch
    from huggingface_hub import snapshot_download
    repo, rev = CLIP[name]
    files = snapshot_download(repo, revision=rev, allow_patterns=["open_clip_config.json", "open_clip_model.safetensors", "open_clip_pytorch_model.bin", "*.txt", "*.json"],
                              ignore_patterns=["example_data/*"] + (["*.bin"] if name == "openclip" else []))
    model, prep = open_clip.create_model_from_pretrained(f"local-dir:{files}")
    tok = open_clip.get_tokenizer(f"local-dir:{files}")
    model.eval().to(device)
    unit = lambda v: v / v.norm(dim=-1, keepdim=True)
    with torch.inference_mode():
        t = {k: unit(model.encode_text(tok(v).to(device))) for k, v in TEXTS.items()}

    return model, prep, t, unit


def clip_batch(name):
    """CPU path used for the small nine-slice screen. Keep slice and person order."""
    import torch
    from PIL import Image
    model, prep, text, unit = _load_clip(name, "cpu")

    @torch.inference_mode()
    def score(stacks):
        flat = stacks.reshape(-1, *stacks.shape[-2:])
        scores = []
        for i in range(0, len(flat), 16):
            batch = torch.stack([prep(Image.fromarray(x).convert("RGB")) for x in flat[i:i + 16]])
            v = unit(model.encode_image(batch))
            scores.append((v @ text[True].T).mean(1) - (v @ text[False].T).mean(1))
        return torch.cat(scores).numpy().reshape(stacks.shape[:2])

    return score


def clip(name: str):
    import torch
    from PIL import Image
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, prep, t, unit = _load_clip(name, device)

    def score(img: np.ndarray) -> float:
        with torch.inference_mode():
            v = unit(model.encode_image(prep(Image.fromarray(img).convert("RGB"))[None].to(device)))
            return float((v @ t[True].T).mean() - (v @ t[False].T).mean())
    return score


def score_group(model: str, split: str, versions) -> dict[str, np.ndarray]:
    """version -> scores, people x slices."""
    score, out = qwen() if model == "qwen" else clip(model), {}
    for v in versions:
        ims = P.load_images(split, v)
        out[v] = np.array([[score(np.asarray(x)) for x in person] for person in ims])
        print(model, split, v, out[v].shape, flush=True)
    return out
