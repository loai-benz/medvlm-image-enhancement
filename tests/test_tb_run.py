import numpy as np

from medvlm import vlm
from scripts.run_tb import run, write_csv, write_summary
from tb.conditions import CONDITIONS
from tb.data import Case


def test_run_writes_answers_and_summary_with_a_fake_model(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path / "cache")
    # the fake model says TB only for enhanced images (brighter mean), Normal otherwise
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: "TB" if len(png) % 2 else "Normal")
    rng = np.random.default_rng(1)
    cases = [Case(f"c{i}", np.repeat(rng.random((40, 40, 1)).astype(np.float32), 3, axis=-1), tb=i % 2 == 0)
             for i in range(6)]
    rows = run(cases, ["m"], backend="fake", example_dir=tmp_path)
    assert len(rows) == len(cases) * len(CONDITIONS)
    assert all(r["pred"] in (True, False) for r in rows)
    assert sorted(p.name for p in tmp_path.glob("*.png")) == sorted(f"{c}.png" for c in CONDITIONS)
    write_csv(rows, tmp_path / "answers.csv")
    write_summary(rows, tmp_path, "test")
    text = (tmp_path / "summary.md").read_text()
    assert "| model | condition |" in text and "balanced_accuracy" in text and (tmp_path / "balanced_accuracy.png").exists()


def test_a_failed_model_call_is_recorded_as_unparsed(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path)

    def broken(png, prompt, model):
        raise TimeoutError("ollama timed out")

    monkeypatch.setitem(vlm.BACKENDS, "broken", broken)
    rows = run([Case("c", np.zeros((20, 20, 3), np.float32), tb=True)], ["m"], backend="broken")
    assert all(r["pred"] is None and r["answer"].startswith("ERROR") for r in rows)
