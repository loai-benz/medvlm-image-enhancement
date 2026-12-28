"""Single-turn MRI inference. No fallback backend, hidden retries or shared TB cache."""
import base64
import hashlib
import io
import json
import math
import re
import time
import urllib.request

import numpy as np
from PIL import Image

from dementia.nine import gpu as runtime

from dementia.conditions import LABELS, QUESTION
from medvlm.vlm import DEFAULT_MODEL, encode_png, parse_choice

PREFIX = "".join(f"[img] SLICE {n}\n" for n in range(1, 10))
PROMPT = PREFIX + QUESTION
MARKER = PREFIX + ("One slice contains a large white square. Which slice is it? "
                   "Answer with only its number from 1 to 9.")
TOP_K = 20
NUM_PREDICT = 32
CONTEXT = 8192
# Ollama template f79eab3dd094 trims the newline after the user role.
# Restore it at the transport boundary, leaving the question and indices intact.
ROLE_SEPARATOR = "\n"
# The project uses a single label order. A leading echo is not a choice.
ECHO = re.compile(r"""^(?:\s*<(?:start|end)_of_image>)*[\s*_`"']*(?:Non-)?Demented[*_`"']*\s+or\b""", re.I)


def parse(text):
    return None if ECHO.match(text) else parse_choice(text, LABELS)


def digest(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def request_settings():
    """Return fresh options so an alternate backend cannot mutate MedGemma settings."""
    return dict(stream=False, options={"temperature": 0, "num_predict": NUM_PREDICT},
                truncate=False, shift=False, logprobs=True, top_logprobs=TOP_K)


def request(stack):
    if len(stack) != 9:
        raise ValueError("One request must contain nine images")
    images = []
    for image in stack:
        if image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError("Expected grayscale uint8")
        png = encode_png(image)
        with Image.open(io.BytesIO(png)) as decoded:
            if not np.array_equal(np.asarray(decoded), image):
                raise ValueError("PNG encoding changed input pixels")
        images.append(base64.b64encode(png).decode("ascii"))
    return dict(model=DEFAULT_MODEL, prompt=PROMPT, images=images, **request_settings())


def api(endpoint, body=None, timeout=600):
    if endpoint == "generate" and body and body.get("model") == DEFAULT_MODEL:
        body = {**body, "prompt": ROLE_SEPARATOR + body["prompt"]}
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/" + endpoint, data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.load(response)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def _model(response):
    for item in response["models"]:
        if item["name"] == DEFAULT_MODEL:
            return item
    raise RuntimeError(f"{DEFAULT_MODEL} missing from Ollama response")


def identity():
    gpu = runtime.identity()
    tag = _model(api("tags"))
    info = api("show", {"model": DEFAULT_MODEL})
    if "vision" not in info.get("capabilities", []):
        raise RuntimeError("Missing Ollama vision capability")
    return dict(model=DEFAULT_MODEL, digest=tag["digest"], gpu=gpu, ollama=api("version")["version"],
                quantization=info["details"]["quantization_level"], template_sha=digest(info["template"]),
                prompt=PROMPT, temperature=0, top_logprobs=TOP_K,
                num_predict=NUM_PREDICT, role_separator=ROLE_SEPARATOR)


def verify_layout(body, model):
    debug = api("generate", {**body, "_debug_render_only": True}).get("_debug_info", {})
    rendered = debug.get("rendered_template", "")
    expected = body["prompt"]
    for i in range(9):
        expected = expected.replace("[img]", f"[img-{i}]", 1)
    expected = "<start_of_turn>user\n" + expected + "<end_of_turn>\n<start_of_turn>model\n"
    if debug.get("image_count") != 9 or rendered.count("[img-") != 9 or rendered != expected:
        raise RuntimeError("Ollama did not demonstrate nine correctly interleaved image/index pairs")
    live = _model(api("ps"))
    if live["digest"] != model["digest"] or live.get("size_vram", 0) <= 0:
        raise RuntimeError("Model changed or GPU offload absent")
    if live["context_length"] != CONTEXT:
        raise RuntimeError("Expected 8192 tokens per slot")
    return {"image_count": 9, "template": rendered, "context": live["context_length"]}


class IncompleteGeneration(RuntimeError):
    """A partial response is evidence of a transport failure, never a prediction."""

    def __init__(self, response):
        super().__init__("Incomplete generation or unexpected token accounting")
        self.evidence = {key: response.get(key) for key in (
            "model", "response", "done", "done_reason", "prompt_eval_count", "eval_count"
        )}


def validate_generation(body, response, context):
    """Require the same completion and token checks for research and demo requests."""
    tokens = response.get("prompt_eval_count", 0)
    generated = response.get("eval_count", 0)
    count = len(body.get("images", []))
    if (response.get("model") != DEFAULT_MODEL or response.get("done") is not True
            or response.get("done_reason") != "stop" or not isinstance(response.get("response"), str)
            or type(tokens) is not int or type(generated) is not int
            or not 1 <= generated <= NUM_PREDICT
            or tokens < max(1, count * 256) or tokens + generated > context):
        raise IncompleteGeneration(response)


def generate(body, context):
    start = time.monotonic()
    response = api("generate", body)
    seconds = time.monotonic() - start
    validate_generation(body, response, context)
    tokens, generated = response["prompt_eval_count"], response["eval_count"]
    logprobs = response.get("logprobs") or []
    first = logprobs[0] if logprobs else {}
    alternatives = first.get("top_logprobs") or []
    return dict(answer=response["response"], seconds=seconds, prompt_tokens=tokens, output_tokens=generated,
                first_token=first.get("token"), alternatives=alternatives)


def label_probes(context):
    """Label-only copy tasks, separated from patient requests and clinical outcomes."""
    labels = ("Demented", "Non-demented")
    replies = [generate(dict(model=DEFAULT_MODEL, prompt=f"Repeat exactly this word and nothing else: {label}",
                             stream=False, options={"temperature": 0, "num_predict": NUM_PREDICT},
                             logprobs=True, top_logprobs=TOP_K),
                        context) for label in labels]
    tokens = [r["first_token"] for r in replies]
    for label, token, reply in zip(labels, tokens, replies):
        if (reply["answer"].strip() != label or not isinstance(token, str) or not token.strip()
                or not label.startswith(token.lstrip()) or not reply["answer"].startswith(token)):
            return None, replies
    return (tokens if tokens[0] != tokens[1] else None), replies


def margin(reply, tokens):
    """Exact, frozen first-token log odds. Missing alternatives are never scored as zero."""
    if not tokens or len(tokens) != 2 or tokens[0] == tokens[1]:
        return None
    pair = []
    for token in tokens:
        matches = [a.get("logprob") for a in reply["alternatives"] if a.get("token") == token]
        if len(matches) != 1 or not isinstance(matches[0], (float, int)):
            return None
        value = float(matches[0])
        if not math.isfinite(value) or value > 0:
            return None
        pair.append(value)
    if sum(math.exp(v) for v in pair) > 1.0001:
        return None
    return pair[0] - pair[1]


def marker_control(marked):
    body = marker_request(1)
    body["images"] = [body["images"][0 if marked else 1]]
    body["prompt"] = "[img] Does the image contain a large white square? Answer only Yes or No."
    return body


def marker_request(position):
    if position not in range(1, 10):
        raise ValueError("Invalid marker position")
    stack = np.full((9, 248, 496), 16, dtype=np.uint8)
    stack[position - 1, 36:212, 160:336] = 255
    return dict(request(stack), prompt=MARKER)
