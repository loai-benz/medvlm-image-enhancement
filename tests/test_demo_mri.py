"""Tests for the nine-slice Brain MRI demo, Ollama request/parser protocol, caching, and TB preservation."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import urllib.error
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
from PIL import Image

import app
import mri_demo
from medvlm import vlm
from tb import conditions as tb_conditions


def _make_fake_pack(root: Path) -> Path:
    """Create a minimal valid 4-case, 27-condition, 9-slice pack for hermetic unit tests."""
    rng = np.random.default_rng(1234)
    examples = []
    cases = [
        ("case_01", 0, "Non-demented", False, True),
        ("case_02", 0.5, "Demented", False, True),
        ("case_03", 1, "Demented", False, True),
        ("case_04", 2, "Demented", True, False),
    ]
    for idx, (cid, cdr, ref, boundary_adj, cov_ok) in enumerate(cases):
        stacks_meta = {}
        for c_idx, cond in enumerate(mri_demo.CONDITIONS):
            cond_dir = root / cid / cond
            cond_dir.mkdir(parents=True, exist_ok=True)
            h, w = (16, 16) if cond in (*mri_demo.FAMILIES["roi_crop"], *mri_demo.FAMILIES["mri_preparation"]) else (12, 24)
            slices = []
            for s in range(1, 10):
                arr = rng.integers(0, 255, size=(h, w), dtype=np.uint8)
                # Ensure distinct, non-constant slices
                arr[0, 0] = (idx * 37 + c_idx * 7 + s) % 250 + 1
                arr[0, 1] = 0
                Image.fromarray(arr, mode="L").save(cond_dir / f"slice_{s:02d}.png", format="PNG")
                slices.append(arr)
            stack = np.stack(slices)
            stacks_meta[cond] = {
                "shape": list(stack.shape),
                "sha256": hashlib.sha256(stack.tobytes()).hexdigest(),
            }
        examples.append(
            {
                "id": cid,
                "cdr": cdr,
                "reference": ref,
                "stacks": stacks_meta,
                "boundary_adjusted": boundary_adj,
                "coverage_proxy_passed": cov_ok,
            }
        )
    manifest = {
        "version": 1,
        "dataset": "OASIS-1",
        "split": "development",
        "slices": 9,
        "pattern": "{id}/{condition}/slice_{position:02d}.png",
        "families": {k: list(v) for k, v in mri_demo.FAMILIES.items()},
        "conditions": list(mri_demo.CONDITIONS),
        "examples": examples,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    return root


@pytest.fixture
def sample_pack(tmp_path, monkeypatch):
    pack_dir = _make_fake_pack(tmp_path / "mri_examples")
    monkeypatch.setenv("MRI_EXAMPLES_DIR", str(pack_dir))
    app.clear_mri_pack_cache()
    yield pack_dir
    app.clear_mri_pack_cache()


def test_conditions_and_families_match_protocol():
    assert len(mri_demo.FAMILIES) == 5
    assert list(mri_demo.FAMILIES) == ["point", "spatial", "brain_mask", "roi_crop", "mri_preparation"]
    assert [len(v) for v in mri_demo.FAMILIES.values()] == [6, 4, 9, 4, 3]
    assert len(mri_demo.CONDITIONS) == 27
    assert mri_demo.CONDITIONS[0] == "original"
    assert len(mri_demo.ENHANCEMENTS) == 26
    assert set(mri_demo.CONDITION_NAMES) == set(mri_demo.CONDITIONS)
    choices = mri_demo.enhancement_choices()
    assert len(choices) == 26
    assert [key for _, key in choices] == list(mri_demo.ENHANCEMENTS)


def test_request_matches_nine_slice_protocol_and_preserves_png_order():
    stack = np.stack([np.full((16, 32), i * 25 + 10, dtype=np.uint8) for i in range(9)])
    stack[:, 0, 0] = 0
    body = mri_demo.build_request(stack)

    assert body["model"] == "medgemma1.5:4b"
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0, "num_predict": 32}
    assert body["truncate"] is False
    assert body["shift"] is False
    assert body["logprobs"] is True
    assert body["top_logprobs"] == 20
    assert body["prompt"] == (
        "[img] SLICE 1\n[img] SLICE 2\n[img] SLICE 3\n"
        "[img] SLICE 4\n[img] SLICE 5\n[img] SLICE 6\n"
        "[img] SLICE 7\n[img] SLICE 8\n[img] SLICE 9\n"
        "Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented"
    )
    assert len(body["images"]) == 9
    for idx, b64_png in enumerate(body["images"]):
        with Image.open(io.BytesIO(base64.b64decode(b64_png, validate=True))) as im:
            assert im.format == "PNG"
            assert im.mode == "L"
            assert np.array_equal(np.asarray(im), stack[idx])

    with pytest.raises(ValueError, match="nine images"):
        mri_demo.build_request(stack[:8])
    with pytest.raises(ValueError, match="grayscale uint8"):
        mri_demo.build_request(stack.astype(np.float32))


def test_parser_matches_reference_cases():
    cases = {
        "Demented": True,
        "Non-demented": False,
        "Demented or Non-demented": None,
        "Non-demented or Demented": None,
        "I am unsure.": None,
        "": None,
        "**Demented**": True,
        "Non-demented.": False,
        "<start_of_image> Non-demented": False,
        "<start_of_image> Demented or Non-demented": None,
    }
    for raw, expected in cases.items():
        assert mri_demo.parse_answer(raw) is expected, raw


def test_outcome_classification():
    assert mri_demo.classify_outcome(False, True, True)[0] == "Corrected"
    assert mri_demo.classify_outcome(True, False, True)[0] == "Worsened"
    assert mri_demo.classify_outcome(True, True, True)[0] == "Unchanged — correct"
    assert mri_demo.classify_outcome(False, False, True)[0] == "Unchanged — incorrect"
    assert mri_demo.classify_outcome(None, True, True)[0] == "Unparsed"
    assert mri_demo.classify_outcome(True, None, False)[0] == "Unparsed"


def test_session_caching_reuses_original_and_invalidates_on_digest_or_pixels(sample_pack, tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path / "tb_cache")
    calls = []
    digest_state = {"digest": "sha256:digest_v1"}

    def fake_api(endpoint, body=None, timeout=600):
        if endpoint in ("tags", "ps"):
            return {"models": [{"name": "medgemma1.5:4b", "context_length": 8192, "digest": digest_state["digest"]}]}
        if endpoint == "generate":
            calls.append(body)
            reply = "Non-demented" if len(calls) == 1 else "Demented"
            return {
                "model": "medgemma1.5:4b",
                "done": True,
                "done_reason": "stop",
                "response": reply,
                "prompt_eval_count": 9 * 256 + 40,
                "eval_count": 2,
                "logprobs": [],
            }
        raise AssertionError(f"Unexpected endpoint {endpoint}")

    cache = mri_demo.MRISessionCache()
    state = {"case": "case_02", "method": "clahe", "token": 1}

    # First comparison: 2 live requests (original + clahe)
    steps = list(app.on_compare("case_02", "clahe", state, cache, api_fn=fake_api))
    assert len(calls) == 2
    assert "Corrected" in steps[-1][2]
    assert "Non-demented" in steps[-1][0]
    assert "Demented" in steps[-1][1]

    # Switch enhancement on same participant: only 1 new request (original cached)
    state2 = {"case": "case_02", "method": "smooth", "token": 2}
    steps2 = list(app.on_compare("case_02", "smooth", state2, cache, api_fn=fake_api))
    assert len(calls) == 3
    assert "Cached in session" in steps2[-1][0]
    assert "live" in steps2[-1][1]

    # Re-comparing clahe on same participant: 0 new requests
    steps3 = list(app.on_compare("case_02", "clahe", state, cache, api_fn=fake_api))
    assert len(calls) == 3
    assert "Cached in session" in steps3[-1][0]
    assert "Cached in session" in steps3[-1][1]

    # Changing model digest invalidates cache
    digest_state["digest"] = "sha256:digest_v2"
    list(app.on_compare("case_02", "clahe", state, cache, api_fn=fake_api))
    assert len(calls) == 5

    # TB disk cache must remain completely untouched
    assert not (tmp_path / "tb_cache").exists()


def test_selection_clears_stale_answers_reenables_compare_and_clears_gallery(sample_pack):
    state = {"case": "case_02", "method": "clahe", "token": 0}
    orig_u, enh_u, info, orig_card, enh_card, outcome, new_state, btn_u, gal_u = app.on_selection_change(
        "case_04", "A_prepared", 5, state
    )
    assert new_state == {"case": "case_04", "method": "A_prepared", "token": 1}
    assert orig_u["value"].mode == "L"
    assert enh_u["value"].mode == "L"
    assert "Boundary-adjusted stack" in info
    assert "Reference: <strong>Demented</strong> (CDR 2)" in info
    assert orig_card == ""
    assert enh_card == ""
    assert outcome == ""
    # Re-enables Compare when cancelling an in-flight comparison
    assert btn_u["interactive"] is True
    # Clears expanded gallery when switching cases
    assert gal_u["value"] == []

    # Switching enhancement on the same case also re-enables Compare
    *_, btn_u2, gal_u2 = app.on_selection_change("case_04", "smooth", 5, new_state)
    assert btn_u2["interactive"] is True
    assert gal_u2 == gr.skip()

    # Slice slider updates the two images and clears stale gallery
    s_orig, s_enh, s_gal = app.on_slice_change("case_04", "A_prepared", 8)
    assert "(slice 8/9)" in s_orig["label"]
    assert "(slice 8/9)" in s_enh["label"]
    assert s_orig["value"].mode == "L"
    assert not np.array_equal(np.asarray(orig_u["value"]), np.asarray(s_orig["value"]))
    assert s_gal["value"] == []

    # Optional visual gallery returns all 26 enhanced slices
    gallery = app.on_load_gallery("case_02", 5)
    assert len(gallery) == 26


def test_stale_async_compare_is_skipped_when_selection_changes(sample_pack):
    state = {"case": "case_02", "method": "clahe", "token": 5}
    cache = mri_demo.MRISessionCache()

    def changing_api(endpoint, body=None, timeout=600):
        if endpoint in ("tags", "ps"):
            return {"models": [{"name": "medgemma1.5:4b", "context_length": 8192, "digest": "sha256:abc"}]}
        # Simulate user changing case mid-request
        app.on_selection_change("case_03", "clahe", 5, state)
        return {
            "model": "medgemma1.5:4b",
            "done": True,
            "done_reason": "stop",
            "response": "Demented",
            "prompt_eval_count": 9 * 256 + 10,
            "eval_count": 2,
        }

    steps = list(app.on_compare("case_02", "clahe", state, cache, api_fn=changing_api))
    assert steps[-1][0] == gr.skip()
    assert steps[-1][1] == gr.skip()
    assert steps[-1][2] == gr.skip()


def test_missing_ollama_shows_clear_error_and_keeps_offline_visuals(sample_pack):
    cache = mri_demo.MRISessionCache()
    state = {"case": "case_02", "method": "clahe", "token": 0}

    def down(endpoint, body=None, timeout=600):
        raise urllib.error.URLError("Connection refused")

    steps = list(app.on_compare("case_02", "clahe", state, cache, api_fn=down))
    assert "Ollama is not reachable" in steps[-1][2]
    assert "`" not in steps[-1][2] and "**" not in steps[-1][2]

    # Visual browsing still works offline
    s_orig, s_enh, s_gal = app.on_slice_change("case_02", "clahe", 3)
    assert s_orig["value"] is not None and s_enh["value"] is not None
    assert s_gal["value"] == []


def test_missing_data_does_not_break_tb(tmp_path, monkeypatch):
    monkeypatch.setenv("MRI_EXAMPLES_DIR", str(tmp_path / "does_not_exist"))
    app.clear_mri_pack_cache()
    orig_u, enh_u, info, _, _, _, _, btn_u, _ = app.on_selection_change("case_02", "clahe", 5, {"token": 0})
    assert orig_u["value"] is None and enh_u["value"] is None
    assert "MRI examples not loaded" in info
    assert btn_u["interactive"] is True

    # TB tab still works identically
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path / "tb_cache")
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: "Normal")
    monkeypatch.setenv("VLM_BACKEND", "fake")
    img = Image.fromarray((np.random.default_rng(0).random((200, 200)) * 255).astype(np.uint8))
    gallery, table = app.run(img, "m")
    assert len(gallery) == len(tb_conditions.CONDITIONS)
    assert [caption for _, caption in gallery[:2]] == ["Original", "Our best method"]
    assert "| Original | Normal |" in table
    app.clear_mri_pack_cache()


def test_one_missing_default_mri_png_does_not_break_startup_or_tb(sample_pack, tmp_path, monkeypatch):
    """Deleting a single PNG in the default case must not prevent app startup or TB."""
    (sample_pack / "case_02" / "original" / "slice_05.png").unlink()
    app.clear_mri_pack_cache()

    # App startup / initial view must succeed gracefully
    case_choices, init_orig, init_enh, init_info, *_ = app._initial_mri_view()
    assert len(case_choices) == 4
    assert init_orig is None and init_enh is None
    assert "Damaged or incomplete MRI data" in init_info

    # Building the full MRI tab must not raise
    rebuilt = app.build_mri_tab()
    assert isinstance(rebuilt, gr.Blocks)

    # Compare must report error gracefully and keep Compare enabled
    cache = mri_demo.MRISessionCache()
    steps = list(app.on_compare("case_02", "clahe", {"case": "case_02", "method": "clahe", "token": 0}, cache))
    assert "Damaged or incomplete MRI data" in steps[-1][2]
    assert steps[-1][3]["interactive"] is True

    # Other undamaged cases remain viewable
    orig_u, enh_u, info, *_ = app.on_selection_change("case_01", "clahe", 5, {"case": "case_02", "token": 0})
    assert orig_u["value"] is not None and enh_u["value"] is not None
    assert "Reference: <strong>Non-demented</strong> (CDR 0)" in info

    # TB remains completely unaffected
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path / "tb_cache")
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: "TB")
    monkeypatch.setenv("VLM_BACKEND", "fake")
    img = Image.fromarray((np.random.default_rng(1).random((200, 200)) * 255).astype(np.uint8))
    gallery, table = app.run(img, "m")
    assert len(gallery) == len(tb_conditions.CONDITIONS)
    assert [caption for _, caption in gallery[:2]] == ["Original", "Our best method"]
    assert "| Original | TB |" in table


def test_tabs_preserve_tb_first_and_mri_second():
    tabs = [b.label for b in app.demo.blocks.values() if isinstance(b, gr.Tab)]
    assert tabs == ["Chest X-ray (TB)", "Brain MRI (dementia)"]


def test_mri_transport_and_invalid_responses_are_not_cached(monkeypatch):
    stack = np.zeros((9, 12, 24), dtype=np.uint8)
    cache = mri_demo.MRISessionCache()
    live = dict(name="medgemma1.5:4b", context_length=4096, digest="test-version")
    reply = dict(model=live["name"], prompt_eval_count=2509, eval_count=2,
                 done=True, done_reason="stop", response="Demented")

    def urlopen(req, timeout):
        if req.full_url.endswith("/api/generate"):
            wire = json.loads(req.data)
            assert wire["prompt"] == "\n" + mri_demo.build_request(stack)["prompt"]
            assert wire["options"] == {"temperature": 0, "num_predict": 32}
            result = reply
        else:
            assert req.full_url.endswith("/api/ps")
            result = {"models": [live]}
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(mri_demo.protocol.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="OLLAMA_CONTEXT_LENGTH"):
        mri_demo.predict_stack(stack, cache, "test-version")
    live["context_length"] = 8192
    with pytest.raises(RuntimeError, match="version"):
        mri_demo.predict_stack(stack, cache, "other-version")
    reply["done_reason"] = "length"
    with pytest.raises(mri_demo.protocol.IncompleteGeneration):
        mri_demo.predict_stack(stack, cache, "test-version")
    assert len(cache) == 0
    reply["done_reason"] = "stop"
    assert mri_demo.predict_stack(stack, cache, "test-version").parsed is True


def test_real_mri_pack():
    """Check all 972 source PNGs and their exact order in the encoded requests."""
    if not mri_demo.default_examples_dir().exists():
        pytest.skip("Private MRI examples are optional")
    pack, error = mri_demo.load_pack()
    assert pack is not None, error
    count = 0
    for case in pack.examples:
        for method in mri_demo.CONDITIONS:
            stack = pack.load(case, method)
            body = mri_demo.build_request(stack)
            assert len(body["images"]) == 9
            for idx, encoded in enumerate(body["images"]):
                with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
                    assert np.array_equal(np.asarray(image), stack[idx])
                count += 1
    assert count == 972
