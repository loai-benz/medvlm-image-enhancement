"""First brain MRI test: MedGemma answers the question for three fixed slices per person, and the majority decides.

    uv run python -m scripts.run_dementia --split dev                                   # all techniques, 66 people
    uv run python -m scripts.run_dementia --split test --conditions original hist_eq median_smooth brain_mask_only brain_hist_eq

Writes the group-level summary to results/dementia/first_test/<split>/. Answers per person and example pictures stay
in cache/ (never in git). Model answers are cached, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from dementia import data
from dementia.conditions import CONDITION_FAMILY, CONDITIONS, LABELS, QUESTION
from medvlm import report
from medvlm.vlm import DEFAULT_MODEL, ask_vlm, parse_choice
from scripts.run_tb import _to_uint8, write_csv


def aggregate_majority(preds: list[bool | None]) -> bool | None:
    """Majority vote over the readable slice answers. A tie or no readable answer is None, which counts as wrong."""
    pos = sum(p is True for p in preds)
    neg = sum(p is False for p in preds)
    return None if pos == neg else pos > neg


def run_slices(participants, models, conditions=tuple(CONDITIONS), backend=None, example_dir=None, log=lambda *_: None) -> list[dict]:
    rows = []
    for model in models:
        for i, p in enumerate(participants):
            for sl in sorted(p.slices):
                for cond in conditions:
                    image = CONDITIONS[cond](p.slices[sl])
                    try:
                        answer = ask_vlm(image, QUESTION, backend, model)
                    except Exception as e:  # one failed call must not abort a long run; it counts as unparsed
                        answer = f"ERROR: {type(e).__name__}: {e}"
                    rows.append({"case": p.id, "slice": sl, "model": model, "condition": cond, "truth": p.demented,
                                 "pred": parse_choice(answer, LABELS), "answer": answer})
                    if example_dir is not None and i == 0 and model == models[0]:
                        Image.fromarray(_to_uint8(image)).save(Path(example_dir) / f"{cond}_slice{sl}.png")
            log(f"[{model} {i + 1}/{len(participants)}]")
    return rows


def aggregate_rows(slice_rows: list[dict]) -> list[dict]:
    """One answer per person, model and condition."""
    groups: dict[tuple, list[dict]] = {}
    for r in slice_rows:
        groups.setdefault((r["model"], r["condition"], r["case"]), []).append(r)
    return [{"case": case, "model": model, "condition": cond, "truth": sub[0]["truth"], "pred": aggregate_majority([r["pred"] for r in sub])}
            for (model, cond, case), sub in sorted(groups.items())]


def write_summary(rows: list[dict], out: Path, title: str, slices) -> None:
    table = report.metrics_table(rows, families=CONDITION_FAMILY)
    report.plot_balanced_accuracy(table, out / "balanced_accuracy.png", title=f"{title} (95% CI)")
    cases = {r["case"]: r["truth"] for r in rows}
    (out / "summary.md").write_text("\n".join([
        f"# {title}", "", f"Question: *{QUESTION}*", "",
        f"{len(cases)} participants ({sum(cases.values())} demented, {len(cases) - sum(cases.values())} non-demented); "
        f"fixed axial slices `{list(slices)}`; aggregation = majority vote (ties/unparsed count as wrong). "
        "Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over participants; "
        "p_vs_original = exact McNemar test against original images.",
        "", report.to_markdown(table), "", "![balanced accuracy](balanced_accuracy.png)", ""]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    ap.add_argument("--backend", default=None, help="ollama (default) or llama_server")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--split", default="dev", choices=["dev", "test"], help="choose techniques on dev, report on test")
    ap.add_argument("--limit", type=int, default=None, help="first N people (quick check; pass --out too)")
    ap.add_argument("--data", default=str(data.ROOT))
    ap.add_argument("--out", default=None, help="default: results/dementia/first_test/<split>")
    args = ap.parse_args()
    out, private = Path(args.out or f"results/dementia/first_test/{args.split}"), Path("cache/dementia/first_test") / args.split
    out.mkdir(parents=True, exist_ok=True)
    (private / "examples").mkdir(parents=True, exist_ok=True)
    ids = data.split_ids(args.data)[args.split][: args.limit]
    people = data.load_participants(args.data, data.DEFAULT_SLICES, ids)
    slice_rows = run_slices(people, args.models, args.conditions, args.backend, private / "examples", lambda m: print(m, flush=True))
    rows = aggregate_rows(slice_rows)
    write_csv(slice_rows, private / "slice_answers.csv")
    write_csv(rows, private / "answers.csv")
    write_summary(rows, out, f"Dementia classification on OASIS-1 ({args.split} split)", data.DEFAULT_SLICES)
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
