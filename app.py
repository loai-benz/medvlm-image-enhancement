"""Live demo: upload a chest X-ray and see MedGemma's answer for the original and every enhanced version."""
import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import ImageOps

from medvlm.vlm import DEFAULT_MODEL, ask_vlm
from tb.conditions import BEST, CONDITIONS, NAMES, QUESTION
from tb.data import Case

SAMPLE = Path(__file__).with_name("sample_tb.png")  # Montgomery MCUCXR_0182_1, a patient with TB
ORDER = ["original", BEST, *(name for name in CONDITIONS if name not in ("original", BEST))]
# the second picture of the gallery is our best method
CSS = "#versions .grid-container > :nth-child(2) { outline: 4px solid #22c55e; outline-offset: -1px; }"


def table(rows):
    return "\n".join(["| method | answer |", "|---|---|", *rows])


def run(image, model):
    if image is None:
        return [], ""
    image = ImageOps.exif_transpose(image).convert("L")
    image.thumbnail((1024, 1024))
    g = np.asarray(image, np.float32) / 255.0
    case = Case("upload", np.repeat(g[..., None], 3, axis=-1), tb=False)
    backend = os.environ.get("VLM_BACKEND", "ollama")
    gallery, rows = [], []
    for name in ORDER:
        shown = CONDITIONS[name](case)
        answer = ask_vlm(shown, QUESTION, backend, model).strip().replace("\n", " ")[:80]
        rows.append(f"| **{NAMES[name]} (our best)** | **{answer}** |" if name == BEST else f"| {NAMES[name]} | {answer} |")
        gallery.append(((np.clip(shown, 0, 1) * 255).astype(np.uint8), "Our best method" if name == BEST else NAMES[name]))
    others = f"<details><summary>Show the other {len(rows) - 2} methods</summary>\n\n{table(rows[2:])}\n\n</details>"
    return gallery, f"{table(rows[:2])}\n\n{others}"


demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(value=str(SAMPLE) if SAMPLE.exists() else None, type="pil", label="chest X-ray"),
            gr.Textbox(value=DEFAULT_MODEL, label="Ollama model")],
    outputs=[gr.Gallery(label="what MedGemma sees", columns=4, elem_id="versions"), gr.Markdown()],
    title="Classical image enhancement for a frozen medical VLM",
    description=f"Question for every image: \"{QUESTION}\"",
)

if __name__ == "__main__":
    demo.launch(css=CSS)
