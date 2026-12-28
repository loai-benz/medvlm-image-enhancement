"""Check the exploratory MRI comparisons without patient data or model calls."""
import csv
from pathlib import Path

import numpy as np
import pytest

from scripts import run_mri_screen as screen


def test_selection_reproducible_and_balanced():
    dev = [screen.data.Case(str(i), (), bool(i % 2)) for i in range(66)]
    demo = ["0", "1", "3"]
    selected = screen.select_ten(dev, demo)
    assert [case.key for case in selected[:3]] == demo
    assert len(set(selected)) == 10 and sum(c.positive for c in selected) == 5
    assert selected == screen.select_ten(dev, demo)
    with pytest.raises(ValueError):
        screen.select_ten(dev, ["0", "0", "1"])


def test_clip_ranking_can_change_with_constant_predicted_class():
    y = np.arange(10) >= 5
    scores = {c: np.full((10, 9), -1.) for c in screen.CONDITIONS}
    scores["stretch"][y] = -0.5
    result = screen.clip_rows("test", y, scores)
    assert result[0]["auroc"] == 0.5 and result[1]["auroc"] == 1
    assert result[0]["balanced_accuracy_pct"] == result[1]["balanced_accuracy_pct"] == 50
    assert result[1]["corrected"] == result[1]["lost"] == 0
    assert result[1]["paired_p"] == 2 / 32 and result[1]["holm_p"] == 1
    scores["stretch"][0, 0] = np.nan
    with pytest.raises(ValueError):
        screen.clip_rows("test", y, scores)


def test_medgemma_requires_complete_replies_and_both_alternatives():
    stack = np.zeros((9, 8, 8), np.uint8)
    content = screen.chat_request(stack)["messages"][0]["content"]
    assert [p["type"] for p in content] == ["image_url", "text"] * 9
    assert "".join(p.get("text", "[img]") for p in content) == screen.ollama.PROMPT
    token = dict(token="Non", top_logprobs=[dict(token="D", logprob=-2), dict(token="Non", logprob=-1)])
    choice = dict(finish_reason="stop", message=dict(content="Non-demented"), logprobs=dict(content=[token]))
    response = dict(choices=[choice], usage=dict(prompt_tokens=2509, completion_tokens=3))
    assert screen.decode(response) == (False, -1)
    choice["finish_reason"] = "length"
    with pytest.raises(ValueError, match="Incomplete"):
        screen.decode(response)
    choice["finish_reason"] = "stop"
    token["top_logprobs"].pop()
    with pytest.raises(ValueError, match="alternatives"):
        screen.decode(response)


def test_published_tables_cover_the_registry_and_use_original_as_reference():
    folder = Path(__file__).resolve().parents[1] / "results/dementia/nine"
    with (folder / "clip_10.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 54
    for model in ("OpenCLIP", "BiomedCLIP"):
        group = [row for row in rows if row["model"] == model]
        assert tuple(row["condition"] for row in group) == screen.CONDITIONS
        for r in group:
            assert int(r["dementia_predictions"]) + int(r["non_dementia_predictions"]) == int(r["n"]) == 10
            assert float(r["change_auroc"]) == pytest.approx(float(r["auroc"]) - float(group[0]["auroc"]))
            assert float(r["change_pp"]) == 10 * (int(r["corrected"]) - int(r["lost"]))
    with (folder / "medgemma_3.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert tuple(r["condition"] for r in rows) == screen.CONDITIONS
    assert all(r["n"] == r["readable"] == r["non_demented"] == "3" and float(r["ba_pct"]) == 50 for r in rows)
