"""Nine-slice brain MRI demonstration backend matching the research protocol.

Uses precomputed real OASIS-1 examples via `mri_examples.MRIExamples` and sends
all nine slices together in one Ollama request to `medgemma1.5:4b`.
Completely separate from Loai's TB inference and cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from dementia.nine import ollama as protocol
from dementia.nine.conditions import CONDITIONS, FAMILIES
from medvlm.vlm import DEFAULT_MODEL
from mri_examples import MRIExamples

build_request = protocol.request
ollama_api = protocol.api

DEFAULT_CASE = "case_02"   # CDR 0.5 — Demented
DEFAULT_METHOD = "clahe"   # Illustrative default, not an established MRI winner
DEFAULT_SLICE = 5          # Middle slice (5 / 9)

FAMILY_LABELS: dict[str, str] = {
    "point": "A. Intensity & contrast",
    "spatial": "B. Spatial filtering",
    "brain_mask": "C. Brain masking & regional",
    "roi_crop": "D. Brain ROI cropping",
    "mri_preparation": "E. MRI preparation",
}

CONDITION_NAMES: dict[str, str] = {
    "original": "Original MRI",
    # A. Intensity and contrast
    "stretch": "Contrast stretch (1–99.5%)",
    "hist_eq": "Histogram equalization",
    "gamma_0.7": "Gamma 0.7 (brighter)",
    "gamma_1.5": "Gamma 1.5 (darker)",
    "clahe": "CLAHE",
    "brain_window": "Brain window (1–99%)",
    # B. Spatial filtering
    "smooth": "Gaussian smoothing",
    "median3": "Median filter (3×3)",
    "unsharp": "Unsharp masking",
    "bilateral": "Bilateral filter",
    # C. Brain masking and regional enhancement
    "hist_eq_brain": "Histogram equalization in brain",
    "clahe_brain": "CLAHE in brain",
    "unsharp_brain": "Unsharp masking in brain",
    "clahe_soft_brain": "Soft CLAHE in brain",
    "brain_only": "Brain only (masked)",
    "clahe_brain_blend": "Blended CLAHE in brain",
    "clahe_mild_brain": "Mild CLAHE in brain",
    "smooth_clahe_mild_brain": "Smoothing + mild CLAHE in brain",
    "dim_outside": "Dim outside brain",
    # D. Brain ROI cropping
    "crop_brain": "Brain ROI crop",
    "crop_smooth": "Brain crop + Gaussian smoothing",
    "crop_brain_window": "Brain crop + brain window",
    "crop_clahe_mild": "Brain crop + mild CLAHE",
    # E. MRI preparation
    "upright": "Upright geometry",
    "normalize": "Upright + tissue normalization",
    "A_prepared": "Full MRI preparation",
}

ENHANCEMENTS: tuple[str, ...] = CONDITIONS[1:]

CONDITION_TO_FAMILY: dict[str, str] = {
    name: family for family, names in FAMILIES.items() for name in names
}


def enhancement_choices() -> list[tuple[str, str]]:
    """Gradio dropdown choices: (readable label grouped by family, internal key)."""
    return [
        (f"{FAMILY_LABELS[CONDITION_TO_FAMILY[name]]} — {CONDITION_NAMES[name]}", name)
        for name in ENHANCEMENTS
    ]


def case_label(meta: dict[str, Any]) -> str:
    """Compact clickable label for an example participant (never exposes subject ID)."""
    cdr = meta["cdr"]
    cdr_text = str(int(cdr)) if float(cdr).is_integer() else str(cdr)
    return f"CDR {cdr_text}"


def default_examples_dir() -> Path:
    env = os.environ.get("MRI_EXAMPLES_DIR", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "mri_examples"


def load_pack(folder: Path | str | None = None) -> tuple[MRIExamples | None, str | None]:
    """Lazily load the prepared MRI examples without ever breaking the TB tab."""
    target = Path(folder) if folder is not None else default_examples_dir()
    if not target.exists():
        return None, (
            f"Prepared MRI examples folder not found at `{target}`.\n\n"
            "Extract the separate private `mri_examples.zip` next to `app.py` "
            "(so `mri_examples/manifest.json` exists), or set `MRI_EXAMPLES_DIR` "
            "to the extracted folder path and restart the app."
        )
    try:
        pack = MRIExamples(target)
        if pack.conditions != CONDITIONS:
            raise ValueError("Unexpected MRI methods or order")
        for i, cdr in enumerate((0, 0.5, 1, 2), 1):
            meta = pack.examples[f"case_{i:02d}"]
            if meta["cdr"] != cdr or meta["reference"] != format_verdict(cdr > 0):
                raise ValueError("Unexpected MRI example label")
    except Exception as exc:
        return None, (
            f"Could not load MRI examples from `{target}`: {exc}\n\n"
            "Verify that `mri_examples.zip` was extracted completely and no files were modified."
        )
    return pack, None


def parse_answer(text: str) -> bool | None:
    return protocol.parse(text) if isinstance(text, str) else None


def format_verdict(pred: bool | None) -> str:
    if pred is True:
        return "Demented"
    if pred is False:
        return "Non-demented"
    return "Unparsed"


def classify_outcome(
    orig_pred: bool | None,
    enh_pred: bool | None,
    reference_positive: bool,
) -> tuple[str, str]:
    """Compare original and enhanced predictions against the reference label.

    Returns (outcome_title, short_explanation).
    """
    if orig_pred is None or enh_pred is None:
        return (
            "Unparsed",
            "At least one model reply could not be parsed as Demented or Non-demented.",
        )
    orig_ok = orig_pred is reference_positive
    enh_ok = enh_pred is reference_positive
    if not orig_ok and enh_ok:
        return (
            "Corrected",
            "Enhancement changed an incorrect original prediction to match the reference label.",
        )
    if orig_ok and not enh_ok:
        return (
            "Worsened",
            "Enhancement changed a correct original prediction to disagree with the reference label.",
        )
    if orig_ok and enh_ok:
        return (
            "Unchanged — correct",
            "Both original and enhanced stacks matched the reference label.",
        )
    return (
        "Unchanged — incorrect",
        "Both original and enhanced stacks disagreed with the reference label.",
    )


def fetch_model_digest(model: str = DEFAULT_MODEL, api_fn=ollama_api) -> str:
    """Query Ollama /api/tags for the exact installed digest of medgemma1.5:4b."""
    tags = api_fn("tags", None, timeout=15)
    for item in tags.get("models", []):
        if item.get("name") == model:
            digest = item.get("digest")
            if not digest:
                raise RuntimeError(f"Ollama returned no digest for {model}")
            return str(digest)
    raise RuntimeError(
        f"Model `{model}` is not installed in Ollama. Run `ollama pull {model}`."
    )


def stack_fingerprint(stack: np.ndarray) -> list[dict[str, Any]]:
    """Ordered per-slice shape and pixel SHA-256 fingerprint."""
    return [
        {
            "shape": list(image.shape),
            "sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
        }
        for image in stack
    ]


def cache_key(stack: np.ndarray, model_digest: str, model: str = DEFAULT_MODEL) -> str:
    """Cache key bound to ordered pixels/shapes, model identity/digest, prompt and config."""
    payload = {
        "model": model,
        "digest": model_digest,
        "prompt": protocol.ROLE_SEPARATOR + protocol.PROMPT,
        "config": protocol.request_settings(),
        "context": protocol.CONTEXT,
        "slices": stack_fingerprint(stack),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StackPrediction:
    raw_answer: str
    parsed: bool | None
    seconds: float
    from_cache: bool
    model_digest: str


class MRISessionCache:
    """In-memory session cache for nine-slice MRI predictions (never touches TB disk cache)."""

    def __init__(self) -> None:
        self._entries: dict[str, StackPrediction] = {}

    def get(self, key: str) -> StackPrediction | None:
        hit = self._entries.get(key)
        if hit is None:
            return None
        return StackPrediction(
            raw_answer=hit.raw_answer,
            parsed=hit.parsed,
            seconds=hit.seconds,
            from_cache=True,
            model_digest=hit.model_digest,
        )

    def put(self, key: str, value: StackPrediction) -> None:
        self._entries[key] = value

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def predict_stack(
    stack: np.ndarray,
    cache: MRISessionCache,
    model_digest: str | None = None,
    api_fn=ollama_api,
) -> StackPrediction:
    """Predict a complete nine-slice stack with session caching."""
    digest = model_digest or fetch_model_digest(DEFAULT_MODEL, api_fn=api_fn)
    key = cache_key(stack, digest, DEFAULT_MODEL)
    cached = cache.get(key)
    if cached is not None:
        return cached

    body = build_request(stack)
    start = time.monotonic()
    response = api_fn("generate", body, timeout=600)
    seconds = time.monotonic() - start

    protocol.validate_generation(body, response, protocol.CONTEXT)
    models = api_fn("ps", None, timeout=15).get("models", [])
    live = next((m for m in models if m.get("name") == DEFAULT_MODEL), {})
    if live.get("digest") != digest:
        raise RuntimeError("Loaded model does not match the selected MedGemma version.")
    if live.get("context_length") != protocol.CONTEXT:
        raise RuntimeError(
            f"Set OLLAMA_CONTEXT_LENGTH={protocol.CONTEXT} and restart Ollama before comparing MRI stacks."
        )

    raw_answer = response["response"].strip()
    pred = StackPrediction(
        raw_answer=raw_answer,
        parsed=parse_answer(raw_answer),
        seconds=seconds,
        from_cache=False,
        model_digest=digest,
    )
    cache.put(key, pred)
    return pred


def slice_image(stack: np.ndarray, slice_number: int) -> Image.Image:
    """Return the exact supplied grayscale slice (1-indexed) without modifying pixels."""
    idx = int(slice_number) - 1
    if idx < 0 or idx >= len(stack):
        raise ValueError("Slice number must be between 1 and 9")
    return Image.fromarray(stack[idx], mode="L")


def format_ollama_error(exc: Exception) -> str:
    if isinstance(exc, (urllib.error.URLError, OSError, TimeoutError)):
        return (
            "Ollama is not reachable at http://127.0.0.1:11434. "
            "Start Ollama and pull medgemma1.5:4b, then click Compare again."
        )
    return f"Inference error: {exc}"
