import io
import json
import math

import pytest

from scripts import run_general_vlm
from scripts.run_general_vlm import ORDERS, letter_prompt, p_tb, table, top_tokens


def top(**p):
    return [{"token": k, "logprob": math.log(v)} for k, v in p.items()]


def test_the_score_follows_the_tb_letter_in_both_orders():
    assert p_tb(top(A=0.6, B=0.2, The=0.2), ORDERS[0]) == pytest.approx(0.75)
    assert p_tb(top(A=0.6, B=0.2, The=0.2), ORDERS[1]) == pytest.approx(0.25)
    assert p_tb([{"token": " a", "logprob": -1.0}], ORDERS[0]) == 1.0  # the other letter is not in the list
    assert p_tb(top(The=0.9), ORDERS[0]) == 0.5


def test_a_model_that_always_prefers_one_letter_scores_one_half():
    always_a = top(A=0.9, B=0.1)
    assert sum(p_tb(always_a, o) for o in ORDERS) / 2 == pytest.approx(0.5)
    assert "A. TB\nB. Normal" in letter_prompt(ORDERS[0]) and "A. Normal\nB. TB" in letter_prompt(ORDERS[1])


def test_table_puts_original_first_and_counts_unparsed_as_wrong():
    rows = [{"case": i, "condition": c, "truth": t, "score": s, "pred": p, "answer": a}
            for c, ss, ps, a in (("clahe", [.9, .8, .1, .2], [True, None, False, False], "x"), ("original", [.9, .1, .2, .3], [True] * 4, "x"),
                                ("smooth", [.1, .1, .1, .1], [None] * 4, None))
            for i, (t, s, p) in enumerate(zip([True, True, False, False], ss, ps))]
    lines = table(rows).splitlines()
    assert lines[2].startswith("| original | 0.500 | – ")
    assert lines[3].startswith("| clahe | 1.000 | +0.500") and lines[3].endswith("| 0.750 | 1 |")
    assert lines[4].startswith("| smooth | 0.500") and lines[4].endswith("| – | – |")  # this question was not asked


def test_an_empty_first_answer_is_asked_again(monkeypatch, tmp_path):
    asked = []

    def urlopen(req, timeout):
        asked.append(json.loads(req.data)["options"]["temperature"])
        found = {"logprobs": [{"top_logprobs": top(A=0.6, B=0.2)}]} if len(asked) == 3 else {"response": ""}
        return io.BytesIO(json.dumps(found).encode())

    monkeypatch.setattr(run_general_vlm, "CACHE", tmp_path)
    monkeypatch.setattr(run_general_vlm.urllib.request, "urlopen", urlopen)
    assert p_tb(top_tokens(b"png", "question", "model"), ORDERS[0]) == pytest.approx(0.75)
    assert asked == [0, 1, 1]
    top_tokens(b"png", "question", "model")
    assert len(asked) == 3  # the second time it comes from the cache
