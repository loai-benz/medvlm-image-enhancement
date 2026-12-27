import math

from medvlm.report import metrics_table, plot_balanced_accuracy, to_markdown


def _rows():
    rows = []
    for i in range(20):
        truth = i < 10
        for cond, correct in (("original", i % 2 == 0), ("clahe", True)):
            rows.append({"case": str(i), "model": "m", "condition": cond, "truth": truth,
                         "pred": truth if correct else (not truth)})
    return rows


def test_metrics_table_with_paired_test_against_original():
    table = {r["condition"]: r for r in metrics_table(_rows())}
    assert table["clahe"]["balanced_accuracy"] == 1.0 and table["original"]["balanced_accuracy"] == 0.5
    assert table["clahe"]["delta_vs_original"] == 0.5 and math.isnan(table["original"]["delta_vs_original"])
    assert table["clahe"]["p_vs_original"] < 0.01 and math.isnan(table["original"]["p_vs_original"])
    lo, hi = table["original"]["ci"]
    assert lo <= 0.5 <= hi


def test_markdown_and_plot(tmp_path):
    table = metrics_table(_rows())
    md = to_markdown(table)
    assert md.startswith("| model | condition |") and "clahe" in md and "[" in md
    plot_balanced_accuracy(table, tmp_path / "b.png")
    assert (tmp_path / "b.png").stat().st_size > 1000
