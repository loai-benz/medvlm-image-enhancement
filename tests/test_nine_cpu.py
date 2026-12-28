"""CPU-only tests. No clinical data, model, network, or GPU."""
import hashlib
import json
import os

import numpy as np
import pytest

from dementia.nine import run as nine, cpu, cache, data
from dementia.nine.benchmark import synthetic_cases


def test_resources_and_benchmark_selection(tmp_path, monkeypatch):
    assert cpu.candidates(8, 8192) == [1, 2, 4, 6]
    assert cpu.candidates(3, 8192) == [1, 2]
    assert cpu.candidates(8, 2048) == [1, 2]
    assert cpu.candidates(16, None) == [1]
    assert cpu.candidates(16, 1500) == [1]
    monkeypatch.setattr(cpu, "resources", lambda: (8, 8192))
    monkeypatch.setattr(nine, "code_hash", lambda: "current")
    assert nine.choose_workers(tmp_path) == 1
    report = tmp_path / "private/cpu_benchmark.json"
    nine.save(report, dict(cpus=8, source="current", seconds={1: 30, 2: 21, 4: 11, 6: 12}))
    assert nine.choose_workers(tmp_path) == 4
    assert nine.choose_workers(tmp_path, 1) == 1
    monkeypatch.setattr(cpu, "resources", lambda: (8, 2048))
    assert nine.choose_workers(tmp_path) == 2
    with pytest.raises(ValueError, match="resource"):
        nine.choose_workers(tmp_path, 6)
    monkeypatch.setattr(nine, "code_hash", lambda: "changed")
    assert nine.choose_workers(tmp_path) == 1


def _worker_threads(_):
    return [os.getenv(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")]


def test_spawned_workers_preserve_inputs_order_and_pixels(tmp_path):
    cases = synthetic_cases(tmp_path, 3)
    names = ("original", "upright", "gamma_0.7", "hist_eq", "smooth")
    serial = cache.prepared(cases, names, tmp_path / "a", "run")
    sources = {c.key: dict(zip(data.LEVELS, c.files)) for c in cases}
    with cpu.pool(2) as dispatch:
        assert list(dispatch(_worker_threads, [1])) == [["1"]*3]
        assert data.inventory({"dev": cases}) == data.inventory({"dev": cases}, dispatch)
        parallel = cache.prepared(cases, names, tmp_path / "b", "run", dispatch)
        assert list(dispatch(data._pixel_hashes, cases)) == list(map(data._pixel_hashes, cases))
        # Hash the original files in the same concatenation order as the legacy run.
        keys = {k: {i: s[data.LEVELS[i % 9]] for i in data.matching.SOURCE} for k, s in sources.items()}
        h = hashlib.sha256()
        for key, paths in keys.items():
            h.update(key.encode())
            for p in paths.values():
                h.update(hashlib.sha256(p.read_bytes()).digest())
        assert data.matching.source_hash(keys, dispatch) == h.hexdigest()
    for i, (old, new) in enumerate(zip(serial, parallel, strict=True)):
        assert new[0].stem == str(i)
        with cache.verified(old) as a, cache.verified(new) as b:
            assert np.array_equal(b["original"], data.read(cases[i]))
            assert all(np.array_equal(a[name], b[name]) for name in names)


def test_cache_resume_binding_and_recovery(tmp_path, monkeypatch):
    cases = synthetic_cases(tmp_path, 2)
    folder = tmp_path / "prepared"
    calls = []
    def stacks(raw, names):
        calls.append(names)
        if len(calls) == 2:
            raise TimeoutError
        return {k: raw for k in names}
    monkeypatch.setattr(data, "stacks", stacks)
    def run(names=("smooth",), protocol="v1"):
        return cache.prepared(cases, names, folder, protocol)
    with pytest.raises(TimeoutError):
        run()
    assert (folder / "0.json").is_file() and not (folder / "1.json").exists()
    files = run()
    assert len(calls) == 3
    assert run() == files and len(calls) == 3
    files[0][0].write_bytes(b"partial")
    with pytest.raises(ValueError, match="preflight"):
        with cache.verified(files[0]):
            pytest.fail("should never load corrupt data")
    run()
    assert len(calls) == 4
    (folder / "1.json").write_text("{")
    run()
    assert len(calls) == 5
    cases[0].files[0].write_bytes(cases[1].files[0].read_bytes())
    run()
    assert len(calls) == 6
    run(names=("median3",))
    assert len(calls) == 8
    run(names=("median3",), protocol="v2")
    assert len(calls) == 10
    run(names=("median3",), protocol="v2")
    assert len(calls) == 10


def test_matching_parallel_frozen_template(tmp_path):
    m = data.matching
    cases = synthetic_cases(tmp_path, 2)
    sources = {c.key: {i: c.files[i % 9] for i in m.SOURCE} for c in cases}
    development = {f"d{i}": sources[cases[i%2].key] for i in range(5)}
    with cpu.pool(2) as dispatch:
        for stage, inputs in (("dev", development), ("internal", sources)):
            a = m.match(tmp_path / "serial", stage, inputs)
            b = m.match(tmp_path / "parallel", stage, inputs, dispatch)
            assert a == b


def test_failed_preflight_never_starts_model(tmp_path, monkeypatch):
    cases = synthetic_cases(tmp_path, 2)
    def invalid(raw, names):
        raise ValueError("mask error")
    monkeypatch.setattr(data, "stacks", invalid)
    monkeypatch.setattr(nine.client, "generate", lambda *_: pytest.fail("unexpected model request"))
    with pytest.raises(ValueError, match="mask error"):
        nine.score_stage(tmp_path, "internal", cases, ["brain_only"], "run", 4096)
    assert not (tmp_path / "internal.complete.json").exists()
    assert not list(tmp_path.rglob("*.npz"))


def test_benchmark_command_is_synthetic_and_cold(tmp_path, monkeypatch):
    from dementia.nine import benchmark as bench
    monkeypatch.setattr(cpu, "resources", lambda: (1, 4096))
    monkeypatch.setattr(data, "oasis1", lambda *_: pytest.fail("clinical data"))
    monkeypatch.setattr(nine.client, "generate", lambda *_: pytest.fail("model"))
    calls = []
    def synthetic(raw, names):
        calls.append(len(names))
        return {name: raw for name in names}
    monkeypatch.setattr(data, "stacks", synthetic)
    for _ in range(2):
        result = bench.benchmark(tmp_path, "fake", count=1)
        assert result["workers"] == 1
    assert calls == [26, 26]
    assert not list(tmp_path.rglob("*.npz"))
    assert json.loads((tmp_path / "private/cpu_benchmark.json").read_text())["cases"] == 1
