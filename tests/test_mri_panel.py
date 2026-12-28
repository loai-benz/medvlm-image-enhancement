"""Synthetic validation for the four-model panel. No scans, network or models."""
import csv

import numpy as np
import pytest

from dementia.nine import run as nine, data, panel, panel_backends as models


def test_panel_matching():
    assert set(models.MODELS) == {"medsiglip", "qwen"}
    assert models.OPTIONAL == ("itemizedclip",)

def test_local_model_loading_disabled(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_BACKEND_VERSION", raising=False)
    with pytest.raises(RuntimeError, match="separate Colab"):
        models.load("qwen")


def test_letters(monkeypatch):
    tokens = [dict(token=" A", logprob=np.log(.3)), dict(token="B", logprob=np.log(.6))]
    assert models.letter_score(tokens, "A") == pytest.approx((1/3, 2))
    assert models.letter_score(tokens[:1], "B") == (0., 1)
    assert models.letter_score([dict(token="yes", logprob=-1)], "B") == (.5, 0)
    images = np.arange(9*4*5, dtype=np.uint8).reshape(9, 4, 5)
    calls = []

    def api(endpoint, body=None):
        if endpoint == "show":
            return dict(capabilities=["vision"], template="test", details=dict(quantization_level="q"))
        if endpoint == "version":
            return dict(version="test")
        if endpoint in ("tags", "ps"):
            return dict(models=[dict(name=models.QWEN, digest="test", size_vram=1, context_length=2048)])
        assert len(body["images"]) == 9
        if body.get("_debug_render_only"):
            text = body["prompt"]
            for i in range(9):
                text = text.replace("[img]", f"[img-{i}]", 1)
            return dict(_debug_info=dict(image_count=9, rendered_template=text))
        calls.append(body)
        return dict(model=models.QWEN, done=True, done_reason="length", prompt_eval_count=1000,
                    logprobs=[dict(top_logprobs=tokens)])

    monkeypatch.setattr(models.client, "api", api)
    _, predict = models.qwen_backend()
    assert predict(images)["score"] == pytest.approx(.5)
    assert calls[0]["images"] == calls[1]["images"]
    assert "A. Demented" in calls[0]["prompt"] and "B. Demented" in calls[1]["prompt"]


def test_paired_scores():
    cases = [data.Case(str(i), (), bool(i % 2)) for i in range(8)]
    original = {c.key: dict(score=float(c.positive)) for c in cases}
    reverse = {c.key: dict(score=float(not c.positive)) for c in reversed(cases)}
    results = {"crop": reverse, "original": original}
    rows = panel.summarize(cases, results, reps=100)
    assert rows[0]["auroc"] == 1
    assert rows[1]["delta"] == rows[1]["delta_low"] == rows[1]["delta_high"] == -1
    del reverse["0"]
    with pytest.raises(ValueError, match="Participant"):
        panel.summarize(cases, results, reps=20)


def test_checkpoint(tmp_path):
    stack = np.zeros((9, 2, 2), dtype=np.uint8)
    path = tmp_path / "item.json"
    panel.checkpoint(path, "a", stack, lambda x: dict(score=.8))
    assert panel.checkpoint(path, "a", stack, None)["score"] == .8
    with pytest.raises(ValueError, match="mismatch"):
        panel.checkpoint(path, "a", stack+1, None)
    with pytest.raises(ValueError, match="mismatch"):
        panel.checkpoint(path, "b", stack, None)


def test_itemized_resampling():
    torch = pytest.importorskip("torch")
    source = np.arange(9, dtype=np.uint8)*30
    stack = np.broadcast_to(source[:, None, None], (9, 51, 84)).copy()
    result = models.itemized_input(stack)
    assert result.shape == (1, 1, 1, 48, 224, 224)
    pixels = ((result[0, 0, 0, :, 112, 112] * .226 + .449)*255).round().to(torch.int64)
    assert np.array_equal(pixels.numpy(), source[models.depth_indices()])
    assert np.array_equal(np.unique(pixels.numpy()), source)
    with pytest.raises(ValueError):
        models.itemized_input(stack[:8])


def test_transfer_only_after_completion(tmp_path, monkeypatch):
    cases = [data.Case(str(i), (), bool(i % 2)) for i in range(33)]
    monkeypatch.setattr(data, "oasis2", lambda work: cases)
    monkeypatch.setattr(data, "verify_audit", lambda _: None)
    monkeypatch.setattr(data, "read", lambda case: np.arange(36, dtype=np.uint8).reshape(9, 2, 2) + np.array([[int(case.key), 0], [0, 0]], dtype=np.uint8))
    def stacks(raw, names):
        assert names == ["original", "smooth"]
        return {"original": raw, "smooth": raw+1}
    monkeypatch.setattr(data, "stacks", stacks)
    internal = [data.Case(str(i), (), bool(i % 2)) for i in range(100)]
    splits = {"internal": internal}
    monkeypatch.setattr(data, "oasis1", lambda work: splits)
    work, target = tmp_path / "primary", tmp_path / "transfer"
    anchor = dict(source=nine.code_hash(), inputs=panel.digest(data.inventory(splits)))
    nine.save(work / "protocol.json", anchor)
    digest = panel.digest
    extra = digest(data.inventory({"followup": cases}))
    nine.save(work / "followup_inputs.json", dict(inputs=extra))
    run_id = digest([digest(anchor), extra])
    selection = dict(names=["smooth", "clahe"])
    nine.save(work / "aggregate/internal_selection.json", selection)
    table = nine.report.table([dict(condition=k, n=100, ba=.5, delta_pp=0, low_pp=-1, high_pp=1)
                               for k in ("original","smooth","clahe","crop_brain","normalize","dim_outside")])
    nine.save(work / "aggregate/internal.csv", table)
    nine.save(work / "internal.complete.json", dict(run=digest(anchor), table=digest(table), selection=selection))
    with pytest.raises(ValueError, match="followup.complete"):
        panel.export(work, target)

    # The second finalist looks better on follow-up. The locked first pick must still transfer.
    table = nine.report.table([dict(condition=k, n=33, ba=v, delta_pp=100*(v-.5), low_pp=-2, high_pp=2)
                               for k, v in [("original", .5), ("smooth", .49), ("clahe", .9)]])
    nine.save(work / "aggregate/followup.csv", table)
    nine.save(work / "followup.complete.json", dict(run=run_id, table=digest(table)))
    for cohort, people, source in [("internal", internal, digest(anchor)), ("followup", cases, run_id)]:
        for case in people:
            for name, stack in stacks(data.read(case), ["original", "smooth"]).items():
                path = work / "private" / cohort / case.key / f"{name}.json"
                nine.save(path, dict(run=source, input=digest([source, panel.request(stack)]),
                                     checksum=digest("mock"), reply="mock"))
    panel.export(work, target)
    panel.export(work, target)
    calls = []
    def predict(stack):
        calls.append(1)
        return dict(score=float(stack[0, 0, 0] % 2))
    monkeypatch.setattr(models, "load", lambda name, rev: (dict(model=name, gpu="mock"), predict))
    for name in models.MODELS:
        with pytest.raises(ValueError, match="pilot"):
            panel.run("test", target, name)
        for stage in ("pilot", "repeat", "test", "test"):
            panel.run(stage, target, name)
    assert len(calls) == 2*(12 + 133*2)
    with monkeypatch.context() as changed:
        changed.setattr(models, "load", lambda name, rev: (dict(model=name, gpu="other"), predict))
        with pytest.raises(ValueError, match="transfer_gpu.json"):
            panel.run("pilot", target, "medsiglip")
    panel.comparison(target)
    for cohort, n in panel.COHORTS.items():
        rows = list(csv.DictReader((target / cohort / "aggregate/transfer.csv").read_text().splitlines()))
        assert len(rows) == 3 and all(r["technique"] == "smooth" and int(r["n"]) == n for r in rows)
        assert rows[0]["enhanced"] == ("0.49" if n == 33 else "0.5")
        assert all(float(r["delta"]) == -1 and r["coverage"] == "98.75%" for r in rows[1:])
        assert not (target / cohort / "itemizedclip").exists()
    (target / "internal/private_inputs.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid transfer"):
        panel.run("test", target, "qwen")
