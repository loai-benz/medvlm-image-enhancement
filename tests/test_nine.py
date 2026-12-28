"""Synthetic MRI protocol and recovery tests. Never read real scans or open a GPU."""
from pathlib import Path
import base64
import io
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from dementia.nine import run as nine, data, ollama as client, report
from dementia.nine import preparation as I
from scripts import mri_download


def phantom(h=248, w=496):
    y, x = np.ogrid[-1:1:complex(0, h), -1:1:complex(0, w)]
    r = (x/.69)**2 + (y/.87)**2
    return np.where(r < 1, np.where(r < .76, 148 + x*25, 197), 0).astype("uint8")


def test_preparation_matches_cleaned_pipeline():
    from dementia import prepare
    raw = phantom()
    names = {"original", "upright", "normalize", "A_prepared"}
    versions = I.render(raw, names)
    assert set(versions) == names
    assert np.array_equal(versions["original"], raw)
    upright = prepare.iso_square_upright(raw.astype(np.float32) / 255)
    expected = prepare.render(upright, "A_prepared")
    assert np.array_equal(versions["A_prepared"], expected)
    other = I.render(phantom(128, 256), names)
    assert other["upright"].shape == (256, 256)
    assert other["A_prepared"].shape == (200, 200)
    assert expected.shape == (400, 400)


def test_empty_mask_does_not_break_independent_conditions(monkeypatch):
    raw = np.zeros((248, 496), np.uint8)
    with pytest.raises(I.InvalidMask, match="Empty"):
        I.render(raw, {"A_prepared"})
    monkeypatch.setattr(I, "_region", lambda *_: pytest.fail("segmentation"))
    out = I.render(raw, {"original", "upright"})
    assert np.array_equal(out["original"], raw)
    monkeypatch.setattr(data, "render", lambda *_: pytest.fail("render"))
    stack = np.stack([raw]*9)
    assert data.stacks(stack, ["original"])["original"] is stack


def test_duplicate_and_missing_files(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "OAS1_9999_MR1_mpr-1_118.jpg").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        data.index(tmp_path)
    with pytest.raises(ValueError, match="Incomplete"):
        data.read(data.Case("test", (), False))


def test_jpeg_archive_repairs_partial_extraction(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    (root / "one.jpg").write_bytes(b"bad")
    path = tmp_path / "oasis.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("one.jpg", b"abc")
        z.writestr("two.jpg", b"def")
    mri_download.extract_jpegs(path, root)
    assert (root / "one.jpg").read_bytes() == b"abc"
    assert (root / "two.jpg").read_bytes() == b"def"
    (root / "extra.jpg").touch()
    with pytest.raises(ValueError, match="inventory"):
        mri_download.extract_jpegs(path, root)


def test_followup_download_extracts_only_required_pairs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with zipfile.ZipFile("scans.zip", "w") as z:
        z.writestr("disc/OAS2_0001_MR1/RAW/mpr-1.nifti.img", b"raw")
        z.writestr("disc/OAS2_0001_MR1/RAW/mpr-2.nifti.img", b"skip")
        z.writestr("disc/OAS1_0001_MR1_mpr-1_anon.hdr", b"header")
    seen = set()
    mri_download.extract_scans("scans.zip", seen)
    assert len(seen) == 2
    assert Path("data/oasis2/scans/OAS2_0001_MR1/RAW/mpr-1.nifti.img").read_bytes() == b"raw"
    with pytest.raises(ValueError, match="Duplicate"):
        mri_download.extract_scans("scans.zip", seen)


def test_volume_scale_and_order():
    a = np.zeros(data.convert.SHAPE, np.float32)
    a[:, 0] = 255
    for n in data.LEVELS:
        a[:, n] = n
    stack = data.volume_reference(a)
    assert stack.shape == (9, 128, 256)
    assert stack[:, 0, 0].tolist() == list(data.LEVELS)
    a[0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        data.volume_reference(a)


@pytest.mark.parametrize("text,value", [
    ("Demented", True), ("Non-Demented.", False), ("<start_of_image> **Non-demented**", False),
    ("Demented or Non-demented", None), ("Non-demented or Demented", None),
    (" <end_of_image> **Demented** or Non-demented", None), ("", None), ("uncertain", None),
])
def test_mri_parser(text, value):
    assert client.parse(text) is value


def stack(i=0):
    raw = np.arange(9*4*5, dtype=np.uint8).reshape(9, 4, 5)
    raw[:, 0, 1] = i
    return raw


def test_inventory_requires_unique_cases_and_pixels(monkeypatch):
    monkeypatch.setattr(data, "read", lambda case: stack())
    a, b = data.Case("a", (), True), data.Case("b", (), False)
    with pytest.raises(ValueError, match="Participant"):
        data.inventory({"dev": [a], "internal": [a]})
    with pytest.raises(ValueError, match="Repeated"):
        data.inventory({"dev": [a], "internal": [b]})


def rendered():
    return "".join(f"[img-{i}] SLICE {i+1}\n" for i in range(9)) + client.QUESTION


def test_input_and_server_layout(monkeypatch):
    body = client.request(stack())
    assert body["prompt"].count("[img]") == 9 and body["prompt"].endswith(client.QUESTION)
    assert body["options"] == {"temperature": 0, "num_predict": 32} and body["truncate"] is False
    assert body["logprobs"] and body["top_logprobs"] == 20
    assert len(body["images"]) == 9
    for j, encoded in enumerate(body["images"]):
        assert np.array_equal(np.array(Image.open(io.BytesIO(base64.b64decode(encoded)))), stack()[j])
    with pytest.raises(ValueError, match="nine"):
        client.request(stack()[:8])
    for bad in ({}, {"image_count": 8, "rendered_template": rendered()},
                {"image_count": 9, "rendered_template": rendered().replace("[img-2]", "[img-1]")}):
        monkeypatch.setattr(client, "api", lambda *args: {"_debug_info": bad})
        with pytest.raises(RuntimeError, match="interleaved"):
            client.verify_layout(body, {})


def test_medgemma_transport_and_cap(monkeypatch):
    captured = []
    def send(req, timeout):
        captured.append(json.loads(req.data))
        return io.BytesIO(b'{}')
    monkeypatch.setattr(client.urllib.request, "urlopen", send)
    for body in [client.request(stack()), client.marker_control(True), client.marker_request(2)]:
        original = body["prompt"]
        client.api("generate", body)
        assert captured[-1]["prompt"] == "\n" + original and body["prompt"] == original
        assert captured[-1]["options"] == {"temperature": 0, "num_predict": 32}
    client.api("generate", dict(body, model="other"))
    assert captured[-1]["prompt"] == original
    monkeypatch.setattr(client, "api", lambda *_: dict(
        model=client.DEFAULT_MODEL, done=True, done_reason="stop", prompt_eval_count=2509,
        eval_count=33, response="1"))
    with pytest.raises(RuntimeError, match="Incomplete"):
        client.generate(body, 8192)


def test_truncation_and_resume(tmp_path, monkeypatch):
    path = tmp_path / "answer.json"
    calls = []
    result = dict(done=True, model=client.DEFAULT_MODEL, done_reason="length", response="Demented",
                  prompt_eval_count=2450, eval_count=2)
    def fake(endpoint, body):
        calls.append(endpoint)
        return result
    monkeypatch.setattr(client, "api", fake)
    with pytest.raises(RuntimeError):
        nine.checkpoint(path, "a", stack(), 4096)
    assert not path.exists()
    result["done_reason"] = "stop"
    assert nine.checkpoint(path, "a", stack(), 4096)
    assert nine.checkpoint(path, "a", stack(), 4096)
    assert len(calls) == 2
    for version, images in [("a", stack(1)), ("b", stack())]:
        with pytest.raises(ValueError, match="Checkpoint"):
            nine.checkpoint(path, version, images, 4096)
    path.write_text(path.read_text().replace("Demented", "Non-demented"))
    with pytest.raises(ValueError, match="Checkpoint"):
        nine.checkpoint(path, "a", stack(), 4096)


def test_paired_outcomes():
    y = {"a": True, "b": False, "c": False}
    preds = {"original": {"b": False, "a": None, "c": False},
             "mask": {"a": True, "b": True, "c": False}}
    rows, _ = report.summarize(y, preds)
    assert rows[0]["ba"] == .5 and rows[0]["unparsed_positive"] == 1
    assert rows[1]["delta_pp"] == 25 and rows[1]["became_parsed"] == 1
    assert rows[1]["corrected"] == rows[1]["lost"] == rows[1]["valid_label_flips"] == 1
    del preds["mask"]["c"]
    with pytest.raises(ValueError, match="Participant"):
        report.summarize(y, preds)


@pytest.mark.parametrize("weak", [False, True])
def test_mocked_study(tmp_path, monkeypatch, weak):
    # Exercise all 2,481 scored requests, stage selection, separate pilots and resume.
    people = [data.Case(str(i), (), i % 2 == 1) for i in range(199)]
    monkeypatch.setattr(data, "oasis1", lambda work, **kw: {"dev": people[:66], "internal": people[66:166]})
    monkeypatch.setattr(data, "oasis2", lambda work, **kw: people[166:])
    monkeypatch.setattr(data, "verify_audit", lambda *_: None)
    monkeypatch.setattr(data, "read", lambda case: stack(int(case.key)))
    monkeypatch.setattr(data, "stacks", lambda raw, names: {name: raw for name in names})
    monkeypatch.setattr(client, "identity", lambda: {"digest": "mock"})
    calls = []
    def fake(endpoint, body=None):
        if endpoint == "ps":
            return {"models": [dict(name=client.DEFAULT_MODEL, digest="mock", size_vram=1, context_length=8192)]}
        if body.get("_debug_render_only"):
            text = body["prompt"]
            for i in range(9):
                text = text.replace("[img]", f"[img-{i}]", 1)
            text = "<start_of_turn>user\n" + text + "<end_of_turn>\n<start_of_turn>model\n"
            return {"_debug_info": dict(rendered_template=text, image_count=9)}
        calls.append(1)
        def response(answer, alternatives=()):
            return dict(done=True, model=client.DEFAULT_MODEL, done_reason="stop", response=answer,
                        logprobs=[dict(token=answer[:3], top_logprobs=list(alternatives))],
                        prompt_eval_count=2450, eval_count=4)
        if "images" not in body:
            return response(body["prompt"].split()[-1])
        decoded = [np.array(Image.open(io.BytesIO(base64.b64decode(img)))) for img in body["images"]]
        if len(decoded) == 1:
            return response("Yes" if 255 in decoded[0] else "No")
        if body["prompt"] == client.MARKER:
            return response(str(next(i for i, a in enumerate(decoded, 1) if 255 in a)))
        assert len(decoded) == 9 and body["prompt"] == client.PROMPT
        # Flat answers with informative first-token ranking should select by AUROC.
        margin = -1. if not weak and decoded[0][0, 1] % 2 else -2.
        return response("Non-demented", [dict(token="Non", logprob=-.5), dict(token="Dem", logprob=margin)])
    monkeypatch.setattr(client, "api", fake)
    nine.run("check", tmp_path)
    with pytest.raises(ValueError, match="marker"):
        nine.run("baseline", tmp_path)
    for stage in ("marker", "pilot", "repeat", "freeze", "baseline", "dev"):
        nine.run(stage, tmp_path)
    if weak:
        assert len(calls) == 1782 + 30
        assert (tmp_path / "aggregate/dev_status.json").exists()
        assert not (tmp_path / "aggregate/dev_selection.json").exists()
        assert len((tmp_path / "aggregate/dev.csv").read_text().splitlines()) == 28
        for stage in ("internal", "audit", "check-followup", "followup"):
            with pytest.raises(ValueError, match="descriptive_only"):
                nine.run(stage, tmp_path)
        assert len(calls) == 1782 + 30
        return
    for stage in ("internal", "check-followup", "followup"):
        nine.run(stage, tmp_path)
    assert len(calls) == 2481 + 2 + 9 + 12 + 3 + 4
    nine.run("internal", tmp_path)
    assert len(calls) == 2481 + 30
    for stage, count in [("dev", 5), ("internal", 2)]:
        selection = json.loads((tmp_path / f"aggregate/{stage}_selection.json").read_text())
        assert len(selection["names"]) == count and selection["metric"] == "auroc"
    assert (tmp_path / "aggregate/followup.png").is_file()
    monkeypatch.setattr(client, "identity", lambda: {"digest": "mock", "gpu": "different"})
    with pytest.raises(ValueError, match="pilot_protocol.json"):
        nine.run("internal", tmp_path)
    assert len(calls) == 2481 + 30


def test_stop_restart_and_reuse_with_partial_checkpoint(tmp_path, monkeypatch):
    cases = [data.Case(str(i), (), bool(i % 2)) for i in range(66)]
    monkeypatch.setattr(data, "read", lambda case: stack(int(case.key)))
    calls = []
    def generate(body, context):
        calls.append(body["images"][0])
        if len(calls) == 2:
            raise TimeoutError
        return {"answer": "Demented"}
    monkeypatch.setattr(client, "generate", generate)
    with pytest.raises(TimeoutError):
        nine.score_stage(tmp_path, "baseline", cases, [], "key", 4096)
    assert not (tmp_path / "baseline.complete.json").exists()
    nine.score_stage(tmp_path, "baseline", cases, [], "key", 4096)
    assert len(calls) == 67 and calls[0] != calls[1] == calls[2]
    assert nine.link(tmp_path, "baseline", "key") == []
    with pytest.raises(ValueError, match="descriptive_only"):
        nine.locked_metric(tmp_path, "key", False)


def test_actual_jpeg_sequence(tmp_path):
    files = []
    for j in data.LEVELS:
        p = tmp_path / f"OAS1_9999_MR1_mpr-1_{j}.jpg"
        a = phantom()
        a[:32, :32] = j
        Image.fromarray(a).save(p)
        files.append(p)
    paths = data.index(tmp_path)["OAS1_9999"]
    case = data.Case("synthetic", tuple(paths[k] for k in data.LEVELS), False)
    src = data.read(case)
    assert src.shape == (9, 248, 496)
    for i, p in enumerate(files):
        with Image.open(p) as im:
            assert np.array_equal(src[i], np.array(im))


def test_model_requires_approved_gpu_and_vision(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "mock")
    monkeypatch.setattr(client.runtime.subprocess, "check_output", lambda *a, **k: "NVIDIA L4, 1")
    def api(endpoint, body=None):
        return {"tags": {"models": [{"name": client.DEFAULT_MODEL, "digest": "mock"}]},
                "version": {"version": "v"}, "show": {"capabilities": ["vision"],
                "template": "test", "details": {"quantization_level": "Q4_K_M"}}}[endpoint]
    monkeypatch.setattr(client, "api", api)
    assert client.identity()["quantization"] == "Q4_K_M"
    monkeypatch.setattr(client.runtime.subprocess, "check_output", lambda *a, **k: "CPU")
    with pytest.raises(RuntimeError, match="L4"):
        client.identity()


@pytest.mark.parametrize("h,w", [(248, 496), (128, 256)])
def test_primary_registry_and_matched_operations(h, w):
    from dementia.nine import conditions as methods
    from core.enhance import gamma_correct, clahe
    from core.preprocess import to_gray, gaussian_blur, unsharp_mask
    from dementia.brain_mask import segment_brain

    assert nine.CONDITIONS == methods.CONDITIONS
    assert len(set(nine.CONDITIONS)) == len(nine.CONDITIONS) == 27
    assert [len(group) for group in nine.FAMILIES.values()] == [6, 4, 9, 4, 3]
    raw = phantom(h, w)
    out = methods.render(raw)
    assert list(out) == list(nine.CONDITIONS)
    assert np.array_equal(out["original"], raw)
    g = to_gray(np.repeat((raw.astype(np.float32)/255)[..., None], 3, axis=2))
    smooth = gaussian_blur(g, 1.5)
    filtered = clahe(smooth, tiles=(4, 4), clip=1.25)
    weight = gaussian_blur(segment_brain(g).astype(np.float32), 8.)
    for name, ref in [("gamma_0.7", gamma_correct(g, .7)), ("unsharp", unsharp_mask(g, 2., 1.)),
                      ("smooth_clahe_mild_brain", smooth + .5*weight*(filtered-smooth))]:
        assert np.array_equal(out[name], np.rint(np.clip(ref, 0, 1)*255).astype(np.uint8))
    for name in methods.FAMILIES["roi_crop"]:
        assert out[name].shape == (w, w)
    for name in methods.FAMILIES["mri_preparation"]:
        assert np.array_equal(out[name], I.render(raw, {name})[name])
    for key, value in out.items():
        assert np.array_equal(value, methods.render(raw, [key])[key])


def test_primary_technical_failure_and_family_lock(monkeypatch):
    from dementia.nine import conditions as methods
    monkeypatch.setattr(methods, "segment_brain", lambda g: np.zeros_like(g, dtype=bool))
    with pytest.raises(I.InvalidMask):
        methods.render(phantom(), ["brain_window"])
    assert set(methods.render(phantom(), ["original", "smooth"])) == {"original", "smooth"}
    rows = [dict(condition=k, reference="original", n=66, ba=.5) for k in methods.CONDITIONS[1:]]
    selection = report.shortlist("dev", rows)
    assert selection["names"] == ["stretch", "smooth", "hist_eq_brain", "crop_brain", "upright"]
    with pytest.raises(ValueError):
        report.shortlist("dev", rows[:-1])


def test_followup_manifest_and_checksum_gate(tmp_path, monkeypatch):
    import hashlib
    from urllib.parse import urlsplit

    manifest = Path(mri_download.__file__).with_name("oasis_followup.json")
    rows = json.loads(manifest.read_text())
    assert [r["kind"] for r in rows] == ["table"] + ["scans"]*5
    assert all(urlsplit(r["url"]).hostname in {"sites.wustl.edu", "download.nrg.wustl.edu"}
               and len(bytes.fromhex(r["sha256"])) == 32 for r in rows)
    assert len({r["sha256"] for r in rows}) == 6
    assert {r["url"].rsplit("/", 1)[1] for r in rows[1:]} == {
        "OAS2_RAW_PART1.tar.gz", "OAS2_RAW_PART2.tar.gz",
        *(f"oasis_cross-sectional_disc{i}.tar.gz" for i in (10, 11, 12))}
    monkeypatch.chdir(tmp_path)
    def fake_download(args, **kwargs):
        Path(args[args.index("-o")+1]).write_bytes(b"synthetic")
    monkeypatch.setattr(mri_download.subprocess, "run", fake_download)
    with pytest.raises(ValueError, match="checksum mismatch"):
        mri_download.followup(manifest)
    assert not Path("data").exists()
    rows[0]["sha256"] = hashlib.sha256(b"synthetic").hexdigest()
    example = tmp_path / "test.json"
    example.write_text(json.dumps(rows[:1]))
    mri_download.followup(example)
    assert Path("data/oasis2/oasis_longitudinal_demographics.xlsx").read_bytes() == b"synthetic"


@pytest.mark.parametrize("unreadable,minority,ba_low,auc_low,status,metric", [
    (6, 5, .51, None, "proceed", "ba"),
    (7, 10, .7, .7, "pause_readability", "ba"),
    (0, 0, .5, .51, "proceed", "auroc"),
    (0, 4, .5, .7, "proceed", "auroc"),
    (0, 5, .49, .7, "proceed", "ba"),
    (1, 12, .5, .5, "descriptive_only", "ba"),
    (0, 0, .5, None, "descriptive_only", "auroc"),
    (0, 4, .51, None, "pause_missing_selection_metric", "auroc"),
])
def test_gate_boundary(unreadable, minority, ba_low, auc_low, status, metric):
    row = dict(n=66, unparsed_positive=unreadable, unparsed_negative=0,
               predicted_positive=minority, predicted_negative=66-unreadable-minority, ba_low=ba_low)
    if auc_low is not None:
        row.update(auroc_low=auc_low, score_n=66)
    result = nine.baseline_gate(row, auc_low is not None)
    assert (result["status"], result["metric"]) == (status, metric)


def test_marker_controls_and_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "verify_layout", lambda *_: {"context": 4096})
    monkeypatch.setattr(client, "generate", lambda *_: {"answer": "Yes"})
    with pytest.raises(ValueError, match="Single-image"):
        nine.technical_stage("marker", tmp_path / "failed-controls", [], {}, {"context": 4096}, "mock")
    replies = iter(["Yes", "No", *map(str, range(1, 9)), "1"])
    monkeypatch.setattr(client, "generate", lambda *_: {"answer": next(replies)})
    with pytest.raises(ValueError, match="localization"):
        nine.technical_stage("marker", tmp_path, [], {}, {"context": 4096}, "mock")
    assert not (tmp_path / "marker.json").exists()
    with pytest.raises(ValueError, match="review-note"):
        nine.review_marker(tmp_path, "mock", "   ")
    with pytest.raises(ValueError, match="evidence"):
        nine.review_marker(tmp_path, "other", "note")
    with pytest.raises(ValueError, match="already recorded"):
        nine.technical_stage("marker", tmp_path, [], {}, {"context": 4096}, "mock")
    nine.review_marker(tmp_path, "mock", "Reviewed slot nine, correct delivery, wrong model answer.")
    reviewed = nine.read_record(tmp_path / "marker.json")
    assert sum(reviewed["passed"]) == 8 and reviewed["review_note"]
    with pytest.raises(ValueError, match="differs"):
        nine.review_marker(tmp_path, "mock", "changed")


def test_token_identity_missing_and_malformed(monkeypatch):
    tokens = ["Dem", "Non"]
    def score(values):
        return client.margin({"alternatives": [dict(token=t, logprob=v) for t, v in values]}, tokens)
    assert score([("Dem", -2), ("Non", -1)]) == -1
    assert score([("Dem", -1), ("Non", -3)]) == 2
    for bad in [[], [("Dem", -2)], [("D", -1), ("Non", -2)], [(" Dem", -2), ("Non", -3)],
                [("Dem", -1), ("Non", float("nan"))], [("Dem", 0), ("Non", 0)],
                [("Dem", -1), ("Dem", -2), ("Non", -2)]]:
        assert score(bad) is None
    monkeypatch.setattr(client, "generate", lambda *_: dict(answer="Demented", first_token="Dem"))
    assert client.label_probes(4096)[0] is None


def test_readability_and_paired_auroc():
    truth = dict(a=True, b=True, c=False, d=False)
    preds = dict(original=dict(a=None, b=False, c=False, d=False),
                 smooth=dict(a=True, b=True, c=False, d=None))
    scores = dict(original=dict(a=-3, b=-2, c=-1, d=0), smooth=dict(a=1, b=2, c=-1, d=0))
    rows, _ = report.summarize(truth, preds, reps=100, scores=scores)
    row = rows[1]
    assert row["readable_n"] == 2 and row["readable_reference_ba"] == .5
    assert row["readable_ba"] == 1 and row["readable_delta_pp"] == 50
    assert row["readable_corrected"] == row["corrected_by_parsing"] == row["lost_by_parsing"] == 1
    assert row["auroc_delta"] == row["auroc_delta_low"] == row["auroc_delta_high"] == 1
    scores["smooth"]["b"] = None
    preds["smooth"]["b"] = None
    rows, _ = report.summarize(truth, preds, reps=100, scores=scores)
    assert rows[1]["score_n"] == 3 and "auroc" not in rows[1]
    assert "readable_ba" not in rows[1] and rows[1]["readable_positive"] == 0


def test_selection_metric_is_locked():
    rows = [dict(condition=k, n=66, reference="original", ba=.5, auroc=.5)
            for k in nine.CONDITIONS[1:]]
    rows[1]["auroc"] = .9
    assert report.shortlist("dev", rows, "ba")["names"][0] == "stretch"
    assert report.shortlist("dev", rows, "auroc")["names"][0] == "hist_eq"
    assert report.shortlist("internal", rows[:5], "auroc")["names"][0] == "hist_eq"
    del rows[1]["auroc"]
    with pytest.raises(ValueError, match="ranking metric"):
        report.shortlist("internal", rows[:5], "auroc")


def test_pilot_readability(tmp_path, monkeypatch):
    people = [data.Case(str(i), (), False) for i in range(12)]
    monkeypatch.setattr(client, "verify_layout", lambda *_: {"context": 4096})
    monkeypatch.setattr(client, "label_probes", lambda *_: (None, []))
    monkeypatch.setattr(data, "read", lambda case: stack(int(case.key)))
    replies = iter(["Demented"]*10 + ["unknown"]*2)
    monkeypatch.setattr(client, "generate", lambda *_: dict(answer=next(replies), seconds=.1))
    with pytest.raises(ValueError, match="unreadable"):
        nine.technical_stage("pilot", tmp_path, people, {}, {"context": 4096}, "mock")
    assert not (tmp_path / "pilot.json").exists()


def test_marker_multiple_misses_stay_blocked(tmp_path, monkeypatch):
    replies = iter(["Yes", "No", *map(str, range(1, 8)), "1", "1"])
    monkeypatch.setattr(client, "verify_layout", lambda *_: {"context": 4096})
    monkeypatch.setattr(client, "generate", lambda *_: {"answer": next(replies)})
    with pytest.raises(ValueError, match="localization"):
        nine.technical_stage("marker", tmp_path, [], {}, {"context": 4096}, "mock")
    with pytest.raises(ValueError, match="one missed"):
        nine.review_marker(tmp_path, "mock", "reviewed")
    assert not (tmp_path / "marker.json").exists()


def test_development_only_template_and_lock(tmp_path, monkeypatch):
    m = data.matching
    keys = ["dev1", "dev2", "internal", "followup"]
    paths = {}
    for i, key in enumerate(keys):
        paths[key] = tmp_path / f"{key}.img"
        paths[key].write_bytes(bytes([i]))
        paths[key].with_suffix(".hdr").write_bytes(b"hdr")
    monkeypatch.setattr(m, "profile", lambda p: p.stem)
    fits = []
    def fit(profiles):
        fits.append(profiles)
        return dict(template=np.array([[2.]]), template_valid=np.array([[True]]),
                    level_shift=[-30, 38], ncc=[.9, .95], pitch=[0., 0.])
    monkeypatch.setattr(m.anatomy, "match_levels", fit)
    def register(profile, t, valid):
        assert profile in keys[2:] and t.item() == 2 and valid.item()
        return .8, 0, 3, 0.
    monkeypatch.setattr(m.anatomy, "register", register)
    dev = {k: paths[k] for k in keys[:2]}
    rows, checksum = m.match(tmp_path, "dev", dev)
    assert rows["dev1"]["levels"] == list(range(128, 161, 4))
    assert rows["dev2"]["levels"] == list(range(100, 133, 4))
    assert m.match(tmp_path, "dev", dev) == (rows, checksum)
    for key in keys[2:]:
        entry, _ = m.match(tmp_path, key, {key: paths[key]})
        assert entry[key]["levels"] == list(range(112, 145, 4))
    assert fits == [keys[:2]]
    paths["dev1"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="inputs changed"):
        m.match(tmp_path, "dev", dev)


def test_matched_volume_preserves_native_reference(monkeypatch):
    a = np.broadcast_to(np.arange(256, dtype=np.float32)[None, :, None], data.convert.SHAPE)
    monkeypatch.setattr(data.convert, "load_raw", lambda _: a)
    case = data.Case("scan", (Path("raw"),), True, data.matching.levels(8), 8)
    assert data.read(case)[:, 0, 0].tolist() == list(range(110, 143, 4))
    assert data.matching.covered(case.levels, case.shift)
    assert not data.matching.covered(data.LEVELS, 16)


def test_all_mask_previews_and_failure(tmp_path, monkeypatch):
    cases = [data.Case(str(i), (), False) for i in range(4)]
    monkeypatch.setattr(data, "read", lambda c: stack(int(c.key)))
    calls = []
    def check(raw, names):
        calls.append(int(raw[0, 0, 1]))
        return {name: raw for name in names}
    monkeypatch.setattr(data, "stacks", check)
    checks = nine.previews(cases, tmp_path / "dev.png", masks=True)
    assert calls == [0, 1, 2, 3] and checks["slices"] == 36
    assert (tmp_path / "dev/002.png").is_file()
    def fails(raw, names):
        if raw[0, 0, 1] == 3:
            raise I.InvalidMask("empty")
        return check(raw, names)
    monkeypatch.setattr(data, "stacks", fails)
    with pytest.raises(ValueError, match="Case 4"):
        nine.previews(cases, tmp_path / "bad/dev.png", masks=True)


def test_image_tag_echo_does_not_pass_negative_control(tmp_path, monkeypatch):
    replies = iter(["Yes", "<start_of_image><end_of_image>No"])
    monkeypatch.setattr(client, "generate", lambda *_: {"answer": next(replies)})
    with pytest.raises(ValueError, match="Single-image"):
        nine.technical_stage("marker", tmp_path, [], {}, {"context": client.CONTEXT}, "mock")
    assert not (tmp_path / "marker.json").exists()
    assert len(list((tmp_path / "private").glob("controls-*.json"))) == 1


def test_conflicting_folder_and_reference_block_matching(tmp_path, monkeypatch):
    from types import SimpleNamespace

    image = tmp_path / "images" / "Non Demented" / "OAS1_9999_MR1_mpr-1_118.jpg"
    image.parent.mkdir(parents=True)
    image.touch()
    monkeypatch.setattr(data.oasis, "load_clinical", lambda _: {"OAS1_9999": SimpleNamespace(cdr=1)})
    with pytest.raises(ValueError, match="discrepancies"):
        data.oasis1(tmp_path / "work", root=tmp_path)


def test_failed_control_blocks_another_trial(tmp_path, monkeypatch):
    answers = iter(["Yes", "<start_of_image>No"])
    monkeypatch.setattr(client, "generate", lambda *_: {"answer": next(answers)})
    with pytest.raises(ValueError, match="Single-image"):
        nine.technical_stage("marker", tmp_path, [], {}, {"context": client.CONTEXT}, "mock")
    monkeypatch.setattr(client, "generate", lambda *_: pytest.fail("repeated failed control"))
    with pytest.raises(ValueError, match="already recorded"):
        nine.technical_stage("marker", tmp_path, [], {}, {"context": client.CONTEXT}, "mock")


def test_marker_truncation_keeps_completed_evidence(tmp_path, monkeypatch):
    replies = iter(["Yes", "No", "1", "2"])
    def generate(endpoint, body):
        answer = next(replies)
        return dict(model=client.DEFAULT_MODEL, response=answer, done=True,
                    done_reason="length" if answer == "2" else "stop",
                    eval_count=32 if answer == "2" else 2, prompt_eval_count=2509)
    monkeypatch.setattr(client, "api", generate)
    layout = {"context": client.CONTEXT}
    monkeypatch.setattr(client, "verify_layout", lambda *_: layout)
    with pytest.raises(RuntimeError, match="Incomplete"):
        nine.technical_stage("marker", tmp_path, [], {}, layout, "mock")
    evidence = tmp_path / "private/marker_attempt"
    assert nine.read_record(evidence / "position-1.json")["answer"] == "1"
    failure = nine.read_record(evidence / "position-2.json")
    assert failure["done_reason"] == "length" and failure["response"] == "2"
    assert "images" not in failure and not (tmp_path / "marker.json").exists()
