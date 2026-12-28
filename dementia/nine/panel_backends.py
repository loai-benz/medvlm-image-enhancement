"""Frozen MRI VLMs. Each scorer sees exactly nine grayscale slices and no metadata."""
from importlib.metadata import version
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from dementia.nine import gpu as runtime

from dementia.nine import ollama as client

QWEN = "qwen2.5vl:7b"
MODELS = ("qwen", "medsiglip")
OPTIONAL = ("itemizedclip",)
ITEMIZED = "HLIPSN_BiomedBERT_81616_itemizedclip"
TEXTS = [
    ["an axial brain MRI with no signs of dementia", "a T1-weighted brain MRI of a person without dementia"],
    ["an axial brain MRI showing signs of dementia", "a T1-weighted brain MRI of a person with dementia"],
]
SYSTEM = "Read the images and answer the question with the single letter of the best option. Output only the letter."


def qwen_body(stack, positive):
    body = client.request(stack)
    labels = ["Non-demented", "Demented"]
    if positive == "A":
        labels.reverse()
    question = ("Does this brain MRI show signs of dementia?\n"
                f"A. {labels[0]}\nB. {labels[1]}\nAnswer with one letter.")
    body.update(model=QWEN, system=SYSTEM, logprobs=True, top_logprobs=20,
                prompt=client.PROMPT.removesuffix(client.QUESTION) + question)
    body["options"]["num_predict"] = 1
    return body


def letter_score(tokens, positive):
    """Renormalize the reported A/B alternatives. Flag truncated evidence separately."""
    masses = {"A": 0., "B": 0.}
    for token in tokens:
        letter = token["token"].strip(" \n\t.():*").upper()
        if letter in masses:
            value = float(token["logprob"])
            if not math.isfinite(value) or value > 0:
                raise ValueError("Invalid log probability")
            masses[letter] = max(masses[letter], math.exp(value))
    total = sum(masses.values())
    return (masses[positive] / total if total else .5), sum(x > 0 for x in masses.values())


def ollama_model(endpoint):
    for row in client.api(endpoint)["models"]:
        if row["name"] == QWEN:
            return row
    raise RuntimeError(f"{QWEN} missing from {endpoint}")


def qwen_backend():
    info = client.api("show", {"model": QWEN})
    if "vision" not in info.get("capabilities", []):
        raise RuntimeError("Qwen vision support missing")
    tag = ollama_model("tags")["digest"]
    identity = dict(model=QWEN, digest=tag, version=client.api("version")["version"],
                    template=client.digest(info["template"]), quantization=info["details"]["quantization_level"])

    def predict(stack):
        values, counts = [], []
        for positive in "AB":
            body = qwen_body(stack, positive)
            debug = client.api("generate", {**body, "_debug_render_only": True}).get("_debug_info", {})
            expected = body["prompt"]
            for i in range(9):
                expected = expected.replace("[img]", f"[img-{i}]", 1)
            rendered = debug.get("rendered_template", "")
            if debug.get("image_count") != 9 or rendered.count("[img-") != 9 or expected not in rendered:
                raise RuntimeError("Check Qwen image order and rendered question")
            response = client.api("generate", body)
            live = ollama_model("ps")
            if (live["digest"] != tag or live.get("size_vram", 0) <= 0
                    or response.get("model") != QWEN or response.get("done") is not True
                    or response.get("done_reason") not in ("stop", "length")
                    or not 0 < response.get("prompt_eval_count", 0) < live["context_length"]
                    or len(response.get("logprobs") or []) != 1):
                raise RuntimeError("Incomplete Qwen scoring or model mismatch")
            tokens = response["logprobs"][0]["top_logprobs"]
            if not tokens:
                raise RuntimeError("Missing alternatives")
            probability, count = letter_score(tokens, positive)
            values.append(probability)
            counts.append(count)
        return dict(score=float(np.mean(values)), orders=values, letters=counts)

    return identity, predict


def medsiglip_backend(revision):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoProcessor

    repo = "google/medsiglip-448"
    folder = Path(snapshot_download(repo, revision=revision or "main",
                                   allow_patterns=["model.safetensors", "*.json", "*.txt", "*.model"]))
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True).eval().to("cuda")
    tokens = processor.tokenizer(TEXTS[0] + TEXTS[1], return_tensors="pt", padding="max_length",
                                 max_length=64, truncation=True).to("cuda")
    text = model.text_model(input_ids=tokens.input_ids).pooler_output
    unit = torch.nn.functional.normalize
    prototypes = unit(unit(text.float()).reshape(2, 2, -1).mean(1))
    scale = model.logit_scale.float().exp()

    @torch.inference_mode()
    def predict(stack):
        if stack.ndim != 3 or stack.dtype != np.uint8 or len(stack) != 9:
            raise ValueError("Expected nine grayscale images")
        images = [Image.fromarray(a).convert("RGB") for a in stack]
        pixels = processor.image_processor(images=images, return_tensors="pt").pixel_values
        features = unit(model.vision_model(pixel_values=pixels.to("cuda")).pooler_output.float())
        scores = ((features @ prototypes.T) * scale).softmax(-1)[:, 1].cpu().tolist()
        if len(scores) != 9:
            raise ValueError("Missing slice scores")
        return dict(score=float(np.mean(scores)), slices=scores)

    return dict(model=repo, revision=folder.name, texts=TEXTS), predict


def depth_indices():
    """Nearest-exact resampling of nine observations into the published 48 positions."""
    return ((np.arange(48) + .5) * 9 / 48).astype(int)


def itemized_input(stack):
    import torch
    from torch.nn import functional as F

    if stack.ndim != 3 or stack.dtype != np.uint8 or len(stack) != 9:
        raise ValueError("Expected nine grayscale slices")
    height, width = stack.shape[1:]
    dy, dx = max(width - height, 0), max(height - width, 0)
    x = torch.tensor(stack, dtype=torch.float32).unsqueeze(0) / 255
    x = F.pad(x, (dx//2, dx-dx//2, dy//2, dy-dy//2))
    x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    x = F.interpolate(x[None], size=(48, 256, 256), mode="nearest-exact")
    # Study, sequence, channel, depth, row, column. Average ImageNet channel statistics.
    return ((x[:, :, :, 16:240, 16:240] - .449) / .226)[None]


def itemized_backend():
    """Use the authors' brain MRI checkpoint and text-conditioned visual projection."""
    import torch
    from torch.nn.functional import normalize

    root = Path(os.environ["ITEMIZEDCLIP_ROOT"]).resolve()
    src = root / "Radiology_Tasks/src"
    config = src / "open_mri/model_configs" / f"{ITEMIZED}.json"
    weights = Path(os.environ["ITEMIZEDCLIP_WEIGHTS"])
    with weights.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    source = client.digest({str(p.relative_to(src)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(src.rglob("*")) if p.suffix in (".py", ".json")})
    identity = dict(model=ITEMIZED, checkpoint=sha, source=source, texts=TEXTS,
                    sequence="AX_T1", source_indices=depth_indices().tolist())
    sys.path.insert(0, str(src))
    from open_mri import hlip  # registers the brain encoder with timm
    from open_mri.factory import create_model_and_transforms, get_tokenizer
    from open_mri_train.data import chartovec
    from open_clip.factory import _MODEL_CONFIGS

    _MODEL_CONFIGS[ITEMIZED] = json.loads(config.read_text())
    model, _, _ = create_model_and_transforms(ITEMIZED, device="cuda", precision="amp",
                                             output_dict=True, my_custom_model=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    del state
    model.eval()
    tokenizer = get_tokenizer(ITEMIZED)
    sequence = chartovec(identity["sequence"])[None, None].to("cuda")
    with torch.autocast("cuda"):
        text = torch.stack([normalize(model(None, tokenizer([line]).to("cuda"))["text_features"][0], dim=-1)
                            for line in TEXTS[0] + TEXTS[1]])

    @torch.inference_mode()
    def predict(stack):
        volume = itemized_input(stack).to("cuda")
        with torch.autocast("cuda"):
            features = model((volume, sequence), None)
            tokens = normalize(features["image_tokens"], dim=-1)
            visual = features["visual_proj"](text[None], tokens, tokens)[0]
            logits = (normalize(visual, dim=-1).float() * text.float()).sum(-1)
        scores = logits.reshape(2, 2).mean(1)
        return dict(score=float(scores.softmax(0)[1]), logits=scores.cpu().tolist())

    return identity, predict


def load(name, revision=None):
    gpu = runtime.identity()
    if name == "qwen":
        identity, predict = qwen_backend()
    else:
        import torch
        with torch.inference_mode():
            identity, predict = medsiglip_backend(revision) if name == "medsiglip" else itemized_backend()
        packages = ["torch", "torchvision", "transformers", "huggingface_hub"]
        if name == "itemizedclip":
            packages.extend(["open_clip_torch", "timm"])
        identity["versions"] = {p: version(p) for p in packages}
    return dict(gpu=gpu, **identity), predict
