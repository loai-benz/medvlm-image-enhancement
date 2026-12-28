"""Colab allocation tests with a fake CLI. Never allocate real compute."""
import subprocess

import pytest

from dementia.nine import gpu, ollama, panel_backends

EMPTY = "[colab] No active sessions found on server."


def assignment(name, hardware):
    return f"[{name}] endpoint | Hardware: {hardware} | Shape: Standard | Variant: GPU"


def fake_cli(monkeypatch, outcomes):
    calls = []
    replies = iter(outcomes)
    def run(cmd, **kwargs):
        calls.append(cmd)
        reply = next(replies)
        if isinstance(reply, tuple):
            return subprocess.CompletedProcess(cmd, 1, "", reply[0])
        return subprocess.CompletedProcess(cmd, 0, reply, "")
    monkeypatch.setattr(gpu.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("session", gpu.SESSIONS)
@pytest.mark.parametrize("selected", ["A100", "L4", "T4"])
def test_order_and_stop_on_success(monkeypatch, session, selected):
    order = ["A100", "L4", "T4"]
    replies = [EMPTY]
    for device in order[:order.index(selected)]:
        error = ("Backend rejected accelerator 'A100'." if device == "A100"
                 else "Backend returned HTTP 503 while allocating L4.")
        replies.extend([(error,), EMPTY])
    calls = fake_cli(monkeypatch, replies + ["Session READY", assignment(session, selected)])
    assert gpu.allocate(session) == selected
    assert calls[0] == ["colab", "sessions"]
    assert calls[1::2] == [["colab", "new", "-s", session, "--gpu", g]
                           for g in order[:order.index(selected)+1]]
    assert all(cmd == ["colab", "sessions"] for cmd in calls[2::2])


@pytest.mark.parametrize("name", ["?", "mri-nine", "mri-transfer"])
def test_preexisting_or_orphaned_session(monkeypatch, name):
    calls = fake_cli(monkeypatch, [assignment(name, "L4")])
    with pytest.raises(RuntimeError):
        gpu.allocate("mri-nine")
    assert len(calls) == 1


@pytest.mark.parametrize("failure,after", [
    ("Backend returned HTTP 503 while allocating A100.", assignment("mri-nine", "A100")),
    ("Allocation request timed out.", EMPTY),
    ("Login required", EMPTY),
    ("Backend returned HTTP 503 while allocating A100.", ("Cannot list sessions",)),
    ("Backend returned HTTP 503 while allocating A100.", assignment("?", "A100")),
])
def test_no_retry_when_assignment_uncertain(monkeypatch, failure, after):
    calls = fake_cli(monkeypatch, [EMPTY, (failure,), after])
    with pytest.raises(RuntimeError):
        gpu.allocate("mri-nine")
    assert len(calls) == 3


def test_exhaustion_and_locked_resume(monkeypatch):
    rejected = ("Allocation refused (precondition failed).",)
    for locked, expected in [(None, ["A100", "L4", "T4"]), ("L4", ["L4"])]:
        calls = fake_cli(monkeypatch, [EMPTY] + [rejected, EMPTY]*len(expected))
        with pytest.raises(RuntimeError, match="No requested GPU"):
            gpu.allocate("mri-nine", locked)
        assert [command[-1] for command in calls[1::2]] == expected


@pytest.mark.parametrize("device", ["NVIDIA A100-SXM4-40GB", "NVIDIA A100 80GB PCIe", "NVIDIA L4", "Tesla T4"])
def test_both_runners_keep_hardware_and_driver(monkeypatch, device):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    expected = f"{device}, 550.90.07"
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *a, **k: expected)
    monkeypatch.setattr(panel_backends, "qwen_backend", lambda: ({}, None))
    monkeypatch.setattr(ollama, "api", lambda endpoint, *a: {
        "tags": {"models": [{"name": ollama.DEFAULT_MODEL, "digest": "test"}]},
        "show": {"capabilities": ["vision"], "details": {"quantization_level": "test"}, "template": "test"},
        "version": {"version": "test"}}[endpoint])
    assert ollama.identity()["gpu"] == expected
    assert panel_backends.load("qwen")[0]["gpu"] == expected


@pytest.mark.parametrize("device", ["L40S, 1", "T40, 1", "NVIDIA H100, 1", "Tesla T4, 1\nL4, 1", "CPU", "L4, "])
def test_wrong_hardware_fails(monkeypatch, device):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.setattr(gpu.subprocess, "check_output", lambda *a, **k: device)
    with pytest.raises(RuntimeError, match="Expected one"):
        gpu.identity()
