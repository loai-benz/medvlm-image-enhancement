import math

import numpy as np
import pytest

from medvlm.metrics import binary_metrics, bootstrap_ci, dice, mcnemar_exact


def test_binary_metrics_counts_unparsed_as_wrong():
    m = binary_metrics([True, True, False, False], [True, None, False, True])
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5 and m["balanced_accuracy"] == 0.5
    assert m["accuracy"] == 0.5 and m["parsed"] == 0.75 and m["n"] == 4


def test_balanced_accuracy_is_not_fooled_by_always_no():
    truth = [True] * 2 + [False] * 8
    m = binary_metrics(truth, [False] * 10)
    assert m["accuracy"] == 0.8 and m["balanced_accuracy"] == 0.5


def test_binary_metrics_one_class_gives_nan():
    m = binary_metrics([True, True], [True, False])
    assert m["sensitivity"] == 0.5 and math.isnan(m["specificity"])


def test_mcnemar_exact():
    assert mcnemar_exact([True] * 10, [True] * 10) == 1.0
    assert mcnemar_exact([False] * 10, [True] * 10) == pytest.approx(2 * 0.5**10)  # 10 discordant pairs, all one way


def test_bootstrap_ci_brackets_the_mean():
    x = np.random.default_rng(0).normal(5, 1, 200)
    lo, hi = bootstrap_ci(len(x), lambda idx: float(x[idx].mean()))
    assert lo < x.mean() < hi and hi - lo < 0.5


def test_dice():
    a = np.zeros((4, 4), bool)
    a[:2] = True
    assert dice(a, a) == 1.0 and dice(a, ~a) == 0.0 and dice(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 1.0
