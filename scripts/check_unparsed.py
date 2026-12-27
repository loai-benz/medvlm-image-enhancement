"""Post-hoc check: how much of a difference comes from unparsed answers (the model echoing "TB or Normal")?

python -m scripts.check_unparsed results/tb/shenzhen   -> writes unparsed.md next to answers.csv; no model calls."""
import csv
import sys
from pathlib import Path

from medvlm.metrics import binary_metrics, mcnemar_exact
from medvlm.report import to_markdown


def compare(rows: list[dict]) -> list[dict]:
    """Every condition vs. `original` with unparsed answers scored as wrong (the protocol), scored as TB, scored as
    Normal, or left out (only X-rays that were parsed under both conditions)."""
    pred = {}
    for r in rows:
        pred.setdefault(r["condition"], {})[r["case"]] = r["pred"]
    truth = {r["case"]: r["truth"] for r in rows}
    table = []
    for condition in [c for c in pred if c != "original"]:
        for scoring, fill in (("wrong (protocol)", None), ("TB", True), ("Normal", False), ("left out", None)):
            ids = [i for i in truth if scoring != "left out" or None not in (pred["original"][i], pred[condition][i])]
            t = [truth[i] for i in ids]
            a, b = ([fill if pred[c][i] is None else pred[c][i] for i in ids] for c in ("original", condition))
            ok_a, ok_b = ([p == y for p, y in zip(ps, t)] for ps in (a, b))
            table.append({
                "condition": condition, "unparsed scored as": scoring, "n": len(ids),
                "original BA": binary_metrics(t, a)["balanced_accuracy"],
                "condition BA": binary_metrics(t, b)["balanced_accuracy"],
                "fixed": sum(y and not x for x, y in zip(ok_a, ok_b)),
                "broken": sum(x and not y for x, y in zip(ok_a, ok_b)),
                "McNemar p": mcnemar_exact(ok_a, ok_b),
            })
    return table


def main() -> None:
    out = Path(sys.argv[1])
    parse = {"True": True, "False": False, "": None}
    with open(out / "answers.csv", newline="") as f:
        rows = [{**r, "truth": parse[r["truth"]], "pred": parse[r["pred"]]} for r in csv.DictReader(f)]
    text = "# Effect of unparsed answers (post-hoc check)\n\n" + to_markdown(compare(rows)) + "\n"
    (out / "unparsed.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
