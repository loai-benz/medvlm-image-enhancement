"""Live demo: chest X-ray (TB) and nine-slice brain MRI (dementia) enhancement for frozen MedGemma."""
from __future__ import annotations

import html
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

import mri_demo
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


xray = gr.Interface(
    fn=run,
    inputs=[gr.Image(value=str(SAMPLE) if SAMPLE.exists() else None, type="pil", label="chest X-ray"),
            gr.Textbox(value=DEFAULT_MODEL, label="Ollama model")],
    outputs=[gr.Gallery(label="what MedGemma sees", columns=4, elem_id="versions"), gr.Markdown()],
    title="Classical image enhancement for a frozen medical VLM",
    description=f"Question for every image: \"{QUESTION}\"",
)

# ==============================================================================
# Brain MRI (dementia) — Nine-slice desktop presentation interface
# ==============================================================================

MRI_CASE_FALLBACK_CHOICES: list[tuple[str, str]] = [
    ("CDR 0", "case_01"),
    ("CDR 0.5", "case_02"),
    ("CDR 1", "case_03"),
    ("CDR 2", "case_04"),
]

MRI_ENHANCEMENT_CHOICES = mri_demo.enhancement_choices()


@lru_cache(maxsize=4)
def _load_pack_cached(folder_str: str):
    return mri_demo.load_pack(Path(folder_str))


@lru_cache(maxsize=128)
def _load_stack_cached(folder_str: str, case_id: str, condition: str) -> np.ndarray:
    pack, err = _load_pack_cached(folder_str)
    if pack is None:
        raise ValueError(err or "MRI examples not available")
    stack = pack.load(case_id, condition)
    stack.setflags(write=False)
    return stack


def get_mri_pack():
    """Return (pack, error_message) for the active MRI_EXAMPLES_DIR."""
    folder = mri_demo.default_examples_dir().resolve()
    return _load_pack_cached(str(folder))


def clear_mri_pack_cache() -> None:
    _load_stack_cached.cache_clear()
    _load_pack_cached.cache_clear()


def _case_choices_from_pack(pack) -> list[tuple[str, str]]:
    if pack is None:
        return list(MRI_CASE_FALLBACK_CHOICES)
    return [
        (mri_demo.case_label(pack.examples[cid]), cid)
        for cid in sorted(pack.examples)
    ]


def _render_info_strip(pack, err: str | None, case_id: str, method: str) -> str:
    if pack is None:
        safe_err = html.escape(err or "MRI examples pack is missing.").replace("\n\n", "<br><br>").replace("\n", "<br>")
        return (
            '<div class="mri-banner mri-banner-warn">'
            "<strong>MRI examples not loaded.</strong> "
            f"{safe_err}"
            "</div>"
        )
    meta = pack.examples[case_id]
    cdr = meta["cdr"]
    cdr_text = str(int(cdr)) if float(cdr).is_integer() else str(cdr)
    ref = html.escape(meta["reference"])
    family_key = mri_demo.CONDITION_TO_FAMILY[method]
    family_name = html.escape(mri_demo.FAMILY_LABELS[family_key])
    method_name = html.escape(mri_demo.CONDITION_NAMES[method])

    caveat_attr = ""
    if meta.get("boundary_adjusted") or not meta.get("coverage_proxy_passed", True):
        caveat_attr = ' title="Boundary-adjusted stack; missed automated alignment coverage proxy"'

    return (
        '<div class="mri-info-strip">'
        f'<span class="mri-pill mri-pill-ref"{caveat_attr}>Reference: <strong>{ref}</strong> (CDR {cdr_text})</span>'
        f'<span class="mri-meta">Enhancement: <strong>{method_name}</strong> ({family_name})</span>'
        '<span class="mri-meta">Model: <code>medgemma1.5:4b</code> · Fixed prompt · All 9 slices sent together</span>'
        "</div>"
    )


def _render_pred_card(
    title: str,
    pred: mri_demo.StackPrediction | None = None,
    reference_positive: bool | None = None,
    status_text: str | None = None,
) -> str:
    safe_title = html.escape(title)
    if status_text is not None:
        return (
            '<div class="mri-pred-card mri-pred-busy">'
            f'<div class="mri-pred-head">{safe_title}</div>'
            f'<div class="mri-pred-body">{html.escape(status_text)}</div>'
            "</div>"
        )
    if pred is None:
        return ""

    verdict = mri_demo.format_verdict(pred.parsed)
    raw_short = html.escape(pred.raw_answer.replace("\n", " ")[:120]) or "(empty reply)"
    if pred.parsed is None:
        badge_cls = "mri-badge-warn"
        match_txt = "Unreadable answer"
    elif reference_positive is not None and pred.parsed is reference_positive:
        badge_cls = "mri-badge-ok"
        match_txt = "Matches reference"
    else:
        badge_cls = "mri-badge-bad"
        match_txt = "Disagrees with reference"

    timing = "Cached in session" if pred.from_cache else f"{pred.seconds:.1f}s live"
    return (
        '<div class="mri-pred-card">'
        f'<div class="mri-pred-head"><span>{safe_title}</span><span class="mri-timing">{timing}</span></div>'
        '<div class="mri-pred-main">'
        f'<span class="mri-verdict">{html.escape(verdict)}</span>'
        f'<span class="mri-badge {badge_cls}">{match_txt}</span>'
        "</div>"
        f'<div class="mri-raw">Model reply (9-slice stack): <code>{raw_short}</code></div>'
        "</div>"
    )


def _render_outcome_banner(
    outcome: str | None = None,
    detail: str | None = None,
    error: str | None = None,
    busy: str | None = None,
) -> str:
    if error:
        safe_err = html.escape(error)
        return f'<div class="mri-outcome mri-outcome-warn"><span><strong>Comparison unavailable.</strong> {safe_err}</span></div>'
    if busy:
        return f'<div class="mri-outcome mri-outcome-busy"><span><strong>Running MedGemma…</strong> {html.escape(busy)}</span></div>'
    if outcome is None:
        return ""

    cls_map = {
        "Corrected": "mri-outcome-ok",
        "Worsened": "mri-outcome-bad",
        "Unchanged — correct": "mri-outcome-neutral-ok",
        "Unchanged — incorrect": "mri-outcome-neutral-bad",
        "Unparsed": "mri-outcome-warn",
    }
    cls = cls_map.get(outcome, "mri-outcome-idle")
    return (
        f'<div class="mri-outcome {cls}">'
        f'<span class="mri-outcome-title">{html.escape(outcome)}</span>'
        f'<span class="mri-outcome-detail">{html.escape(detail or "")}</span>'
        '<span class="mri-outcome-note">Single example — cohort results pending.</span>'
        "</div>"
    )


def _load_preview_pair(
    case_id: str,
    method: str,
    slice_number: int,
) -> tuple[Image.Image | None, Image.Image | None, Any, str | None]:
    pack, err = get_mri_pack()
    if pack is None:
        return None, None, None, err
    folder_str = str(pack.root)
    try:
        orig_stack = _load_stack_cached(folder_str, case_id, "original")
        enh_stack = _load_stack_cached(folder_str, case_id, method)
        orig_img = mri_demo.slice_image(orig_stack, slice_number)
        enh_img = mri_demo.slice_image(enh_stack, slice_number)
    except Exception as exc:
        return (
            None,
            None,
            None,
            f"Damaged or incomplete MRI data for `{case_id}` / `{method}`: {exc}\n\n"
            "Re-extract `mri_examples.zip` completely without modifying any PNG files. "
            "The Chest X-ray (TB) tab remains unaffected.",
        )
    return orig_img, enh_img, pack, None


def on_selection_change(
    case_id: str,
    method: str,
    slice_number: int,
    state: dict[str, Any],
):
    """Switch case or enhancement: update images immediately, clear stale answers, re-enable Compare."""
    orig_img, enh_img, pack, err = _load_preview_pair(case_id, method, slice_number)
    prev_case = state.get("case")
    # Invalidate comparisons still holding a reference to this session's state.
    state.update(case=case_id, method=method, token=int(state.get("token", 0)) + 1)
    enh_title = f"Enhanced MRI — {mri_demo.CONDITION_NAMES[method]}"
    gallery_update = gr.update(value=[]) if case_id != prev_case else gr.skip()
    return (
        gr.update(value=orig_img, label=f"ORIGINAL MRI (slice {int(slice_number)}/9)"),
        gr.update(value=enh_img, label=f"ENHANCED MRI — {mri_demo.CONDITION_NAMES[method]} (slice {int(slice_number)}/9)"),
        _render_info_strip(pack, err, case_id, method),
        _render_pred_card("Original MRI · 9-slice prediction"),
        _render_pred_card(f"{enh_title} · 9-slice prediction"),
        _render_outcome_banner(),
        state,
        gr.update(interactive=True),
        gallery_update,
    )


def on_slice_change(case_id: str, method: str, slice_number: int):
    """Scrub slice 1–9: update displayed images only, clear stale gallery, preserve stack predictions."""
    orig_img, enh_img, _, _ = _load_preview_pair(case_id, method, slice_number)
    return (
        gr.update(value=orig_img, label=f"ORIGINAL MRI (slice {int(slice_number)}/9)"),
        gr.update(value=enh_img, label=f"ENHANCED MRI — {mri_demo.CONDITION_NAMES[method]} (slice {int(slice_number)}/9)"),
        gr.update(value=[]),
    )


def on_load_gallery(case_id: str, slice_number: int):
    """Lazily populate the optional collapsed visual gallery for all 26 enhancements."""
    pack, _ = get_mri_pack()
    if pack is None:
        return []
    folder_str = str(pack.root)
    items = []
    for cond in mri_demo.ENHANCEMENTS:
        try:
            stack = _load_stack_cached(folder_str, case_id, cond)
            img = mri_demo.slice_image(stack, slice_number)
        except Exception:
            continue
        caption = f"{mri_demo.CONDITION_NAMES[cond]} ({mri_demo.FAMILY_LABELS[mri_demo.CONDITION_TO_FAMILY[cond]].split('.')[0]})"
        items.append((img, caption))
    return items


def on_compare(
    case_id: str,
    method: str,
    state: dict[str, Any],
    cache: mri_demo.MRISessionCache,
    api_fn=mri_demo.ollama_api,
):
    """Run MedGemma on the original 9-slice stack and the selected enhanced 9-slice stack."""
    req_token = int(state.get("token", 0))
    enh_label = f"Enhanced MRI — {mri_demo.CONDITION_NAMES[method]} · 9-slice prediction"
    orig_label = "Original MRI · 9-slice prediction"

    pack, err = get_mri_pack()
    if pack is None:
        yield (
            _render_pred_card(orig_label),
            _render_pred_card(enh_label),
            _render_outcome_banner(error=err or "MRI examples not loaded."),
            gr.update(interactive=True),
        )
        return

    meta = pack.examples[case_id]
    reference_positive = meta["reference"] == "Demented"
    folder_str = str(pack.root)
    try:
        orig_stack = _load_stack_cached(folder_str, case_id, "original")
        enh_stack = _load_stack_cached(folder_str, case_id, method)
    except Exception as exc:
        yield (
            _render_pred_card(orig_label),
            _render_pred_card(enh_label),
            _render_outcome_banner(
                error=f"Damaged or incomplete MRI data for `{case_id}` / `{method}`: {exc}"
            ),
            gr.update(interactive=True),
        )
        return

    yield (
        _render_pred_card(orig_label, status_text="Checking Ollama & session cache…"),
        _render_pred_card(enh_label, status_text="Waiting…"),
        _render_outcome_banner(busy="Connecting to local Ollama (medgemma1.5:4b)…"),
        gr.update(interactive=False),
    )

    try:
        digest = mri_demo.fetch_model_digest(DEFAULT_MODEL, api_fn=api_fn)
    except Exception as exc:
        yield (
            _render_pred_card(orig_label),
            _render_pred_card(enh_label),
            _render_outcome_banner(error=mri_demo.format_ollama_error(exc)),
            gr.update(interactive=True),
        )
        return

    orig_cached = cache.get(mri_demo.cache_key(orig_stack, digest, DEFAULT_MODEL)) is not None
    if not orig_cached:
        yield (
            _render_pred_card(orig_label, status_text="Running MedGemma on original 9-slice stack…"),
            _render_pred_card(enh_label, status_text="Queued (2/2)…"),
            _render_outcome_banner(busy="Evaluating original 9-slice stack (request 1 of 2)…"),
            gr.update(interactive=False),
        )

    try:
        orig_pred = mri_demo.predict_stack(orig_stack, cache, model_digest=digest, api_fn=api_fn)
    except Exception as exc:
        yield (
            _render_pred_card(orig_label),
            _render_pred_card(enh_label),
            _render_outcome_banner(error=mri_demo.format_ollama_error(exc)),
            gr.update(interactive=True),
        )
        return

    if int(state.get("token", 0)) != req_token or state.get("case") != case_id or state.get("method") != method:
        yield (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.update(interactive=True),
        )
        return

    enh_cached = cache.get(mri_demo.cache_key(enh_stack, digest, DEFAULT_MODEL)) is not None
    if not enh_cached:
        progress_msg = (
            "Reused cached original; evaluating enhanced 9-slice stack…"
            if orig_pred.from_cache
            else "Original complete; evaluating enhanced 9-slice stack (request 2 of 2)…"
        )
        yield (
            _render_pred_card(orig_label, orig_pred, reference_positive),
            _render_pred_card(enh_label, status_text="Running MedGemma on enhanced 9-slice stack…"),
            _render_outcome_banner(busy=progress_msg),
            gr.update(interactive=False),
        )

    try:
        enh_pred = mri_demo.predict_stack(enh_stack, cache, model_digest=digest, api_fn=api_fn)
    except Exception as exc:
        yield (
            _render_pred_card(orig_label, orig_pred, reference_positive),
            _render_pred_card(enh_label),
            _render_outcome_banner(error=mri_demo.format_ollama_error(exc)),
            gr.update(interactive=True),
        )
        return

    if int(state.get("token", 0)) != req_token or state.get("case") != case_id or state.get("method") != method:
        yield (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.update(interactive=True),
        )
        return

    outcome, detail = mri_demo.classify_outcome(orig_pred.parsed, enh_pred.parsed, reference_positive)
    yield (
        _render_pred_card(orig_label, orig_pred, reference_positive),
        _render_pred_card(enh_label, enh_pred, reference_positive),
        _render_outcome_banner(outcome=outcome, detail=detail),
        gr.update(interactive=True),
    )


def _initial_mri_view():
    orig_img, enh_img, pack, err = _load_preview_pair(
        mri_demo.DEFAULT_CASE, mri_demo.DEFAULT_METHOD, mri_demo.DEFAULT_SLICE
    )
    case_choices = _case_choices_from_pack(pack)
    info = _render_info_strip(pack, err, mri_demo.DEFAULT_CASE, mri_demo.DEFAULT_METHOD)
    orig_card = _render_pred_card("Original MRI · 9-slice prediction")
    enh_card = _render_pred_card(
        f"Enhanced MRI — {mri_demo.CONDITION_NAMES[mri_demo.DEFAULT_METHOD]} · 9-slice prediction"
    )
    outcome = _render_outcome_banner()
    return case_choices, orig_img, enh_img, info, orig_card, enh_card, outcome


def build_mri_tab() -> gr.Blocks:
    case_choices, init_orig, init_enh, init_info, init_orig_card, init_enh_card, init_outcome = _initial_mri_view()

    with gr.Blocks() as mri_tab:
        session_cache = gr.State(mri_demo.MRISessionCache)
        selection_state = gr.State(
            {"case": mri_demo.DEFAULT_CASE, "method": mri_demo.DEFAULT_METHOD, "token": 0}
        )

        with gr.Row(equal_height=True, elem_classes=["mri-controls"]):
            case_selector = gr.Radio(
                choices=case_choices,
                value=mri_demo.DEFAULT_CASE,
                label="Real OASIS-1 example (4 development cases)",
                scale=5,
            )
            method_selector = gr.Dropdown(
                choices=MRI_ENHANCEMENT_CHOICES,
                value=mri_demo.DEFAULT_METHOD,
                label="Enhancement technique (26 across 5 families)",
                scale=5,
            )
            compare_btn = gr.Button("Compare", variant="primary", scale=1, min_width=130)

        info_strip = gr.HTML(value=init_info)

        with gr.Row(equal_height=True, elem_classes=["mri-compare-row"]):
            with gr.Column(scale=1):
                orig_image = gr.Image(
                    value=init_orig,
                    label=f"ORIGINAL MRI (slice {mri_demo.DEFAULT_SLICE}/9)",
                    type="pil",
                    format="png",
                    interactive=False,
                    height=400,
                    buttons=[],
                )
                orig_pred_html = gr.HTML(value=init_orig_card)
            with gr.Column(scale=1):
                enh_image = gr.Image(
                    value=init_enh,
                    label=f"ENHANCED MRI — {mri_demo.CONDITION_NAMES[mri_demo.DEFAULT_METHOD]} (slice {mri_demo.DEFAULT_SLICE}/9)",
                    type="pil",
                    format="png",
                    interactive=False,
                    height=400,
                    buttons=[],
                )
                enh_pred_html = gr.HTML(value=init_enh_card)

        slice_slider = gr.Slider(
            minimum=1,
            maximum=9,
            step=1,
            value=mri_demo.DEFAULT_SLICE,
            label="Synchronized axial slice (1–9, display only — MedGemma always sees all 9 slices together)",
        )

        outcome_html = gr.HTML(value=init_outcome)

        with gr.Accordion("Optional visual gallery: explore all 26 enhancements for this slice", open=False):
            load_gallery_btn = gr.Button("Load all 26 enhanced slices for current example & slice", size="sm")
            gallery = gr.Gallery(
                columns=6,
                object_fit="contain",
                format="png",
                height=420,
                show_label=False,
            )

        compare_event = compare_btn.click(
            fn=on_compare,
            inputs=[case_selector, method_selector, selection_state, session_cache],
            outputs=[orig_pred_html, enh_pred_html, outcome_html, compare_btn],
            concurrency_limit=1,
        )

        selection_outputs = [
            orig_image,
            enh_image,
            info_strip,
            orig_pred_html,
            enh_pred_html,
            outcome_html,
            selection_state,
            compare_btn,
            gallery,
        ]
        case_selector.change(
            fn=on_selection_change,
            inputs=[case_selector, method_selector, slice_slider, selection_state],
            outputs=selection_outputs,
            cancels=[compare_event],
        )
        method_selector.change(
            fn=on_selection_change,
            inputs=[case_selector, method_selector, slice_slider, selection_state],
            outputs=selection_outputs,
            cancels=[compare_event],
        )
        slice_slider.change(
            fn=on_slice_change,
            inputs=[case_selector, method_selector, slice_slider],
            outputs=[orig_image, enh_image, gallery],
        )
        load_gallery_btn.click(
            fn=on_load_gallery,
            inputs=[case_selector, slice_slider],
            outputs=[gallery],
        )

    return mri_tab


mri = build_mri_tab()

demo = gr.TabbedInterface([xray, mri], ["Chest X-ray (TB)", "Brain MRI (dementia)"])

APP_CSS = """
.mri-info-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding: 8px 14px;
    border-radius: 8px;
    background: var(--block-background-fill, #f8fafc);
    border: 1px solid var(--border-color-primary, #e2e8f0);
    font-size: 0.95rem;
}
.mri-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.9rem;
}
.mri-pill-ref {
    background: rgba(37, 99, 235, 0.12);
    color: var(--body-text-color, #1e293b);
    border: 1px solid rgba(37, 99, 235, 0.25);
}
.mri-pill-amber {
    background: rgba(217, 119, 6, 0.14);
    color: var(--body-text-color, #92400e);
    border: 1px solid rgba(217, 119, 6, 0.35);
}
.mri-meta {
    color: var(--body-text-color-subdued, #475569);
    font-size: 0.92rem;
}
.mri-banner-warn {
    padding: 12px 16px;
    border-radius: 8px;
    background: rgba(217, 119, 6, 0.12);
    border: 1px solid rgba(217, 119, 6, 0.4);
    font-size: 0.95rem;
}
.mri-pred-card {
    padding: 10px 14px;
    border-radius: 8px;
    border: 1px solid var(--border-color-primary, #e2e8f0);
    background: var(--block-background-fill, #ffffff);
}
.mri-pred-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--body-text-color-subdued, #475569);
    margin-bottom: 4px;
}
.mri-timing {
    font-weight: 400;
    font-size: 0.82rem;
}
.mri-pred-main {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
}
.mri-verdict {
    font-size: 1.25rem;
    font-weight: 700;
}
.mri-badge {
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
}
.mri-badge-ok {
    background: rgba(22, 163, 74, 0.15);
    color: #15803d;
}
.mri-badge-bad {
    background: rgba(220, 38, 38, 0.14);
    color: #b91c1c;
}
.mri-badge-warn {
    background: rgba(217, 119, 6, 0.16);
    color: #b45309;
}
.mri-raw {
    font-size: 0.84rem;
    color: var(--body-text-color-subdued, #64748b);
}
.mri-pred-body {
    font-size: 0.92rem;
    color: var(--body-text-color-subdued, #64748b);
}
.mri-outcome {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    border-radius: 8px;
    border: 1px solid var(--border-color-primary, #e2e8f0);
    font-size: 0.96rem;
}
.mri-outcome-title {
    font-size: 1.08rem;
    font-weight: 700;
}
.mri-outcome-note {
    margin-left: auto;
    font-size: 0.84rem;
    color: var(--body-text-color-subdued, #64748b);
}
.mri-outcome-ok {
    background: rgba(22, 163, 74, 0.12);
    border-color: rgba(22, 163, 74, 0.35);
}
.mri-outcome-bad {
    background: rgba(220, 38, 38, 0.11);
    border-color: rgba(220, 38, 38, 0.35);
}
.mri-outcome-neutral-ok {
    background: rgba(37, 99, 235, 0.09);
    border-color: rgba(37, 99, 235, 0.28);
}
.mri-outcome-neutral-bad {
    background: rgba(100, 116, 139, 0.12);
    border-color: rgba(100, 116, 139, 0.35);
}
.mri-outcome-warn {
    background: rgba(217, 119, 6, 0.12);
    border-color: rgba(217, 119, 6, 0.38);
}
.mri-outcome-busy {
    background: rgba(37, 99, 235, 0.08);
    border-color: rgba(37, 99, 235, 0.28);
}
"""

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        css=CSS + "\n" + APP_CSS,
    )
