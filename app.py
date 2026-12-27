"""Live demo: upload a chest X-ray and see MedGemma's answer for the original and every enhanced version."""
import os

import gradio as gr
import numpy as np
from PIL import ImageOps

from medvlm.vlm import DEFAULT_MODEL, ask_vlm, parse_choice
from tb.conditions import CONDITIONS, LABELS, QUESTION
from tb.data import Case


def run(image, model):
    if image is None:
        return [], ""
    image = ImageOps.exif_transpose(image).convert("L")
    image.thumbnail((1024, 1024))
    g = np.asarray(image, np.float32) / 255.0
    case = Case("upload", np.repeat(g[..., None], 3, axis=-1), tb=False)
    backend = os.environ.get("VLM_BACKEND", "ollama")
    gallery, lines = [], ["| condition | answer | read as |", "|---|---|---|"]
    for name, condition in CONDITIONS.items():
        shown = condition(case)
        answer = ask_vlm(shown, QUESTION, backend, model).strip().replace("\n", " ")
        verdict = {True: "TB", False: "Normal", None: "unparsed"}[parse_choice(answer, LABELS)]
        lines.append(f"| {name} | {answer[:80]} | {verdict} |")
        gallery.append(((np.clip(shown, 0, 1) * 255).astype(np.uint8), name))
    return gallery, "\n".join(lines)


demo = gr.Interface(
    fn=run,
    inputs=[gr.Image(type="pil", label="chest X-ray"), gr.Textbox(value=DEFAULT_MODEL, label="Ollama model")],
    outputs=[gr.Gallery(label="what MedGemma sees", columns=4), gr.Markdown()],
    title="Classical image enhancement for a frozen medical VLM",
    description=f"Question for every image: \"{QUESTION}\"",
)

if __name__ == "__main__":
    demo.launch()
