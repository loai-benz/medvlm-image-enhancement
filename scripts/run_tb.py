"""Ask MedGemma about every X-ray of a split under every condition and write results/tb/<split>/ (answers are cached,
so an interrupted run resumes and a rerun makes no new model calls)."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from medvlm import report
from medvlm.vlm import DEFAULT_MODEL, ask_vlm, parse_choice
from tb import data
from tb.conditions import CONDITIONS, LABELS, QUESTION


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def run(cases, models, conditions=tuple(CONDITIONS), backend=None, example_dir=None, log=lambda *_: None) -> list[dict]:
    rows = []
    for model in models:  # one model at a time, so Ollama does not swap models between calls
        for i, case in enumerate(cases):
            for cond in conditions:
                image = CONDITIONS[cond](case)
                try:
                    answer = ask_vlm(image, QUESTION, backend, model)
                except Exception as e:  # one failed call must not abort a long run; it counts as unparsed
                    answer = f"ERROR: {type(e).__name__}: {e}"
                rows.append({"case": case.id, "model": model, "condition": cond, "truth": case.tb,
                             "pred": parse_choice(answer, LABELS), "answer": answer})
                if example_dir is not None and i == 0 and model == models[0]:
                    Image.fromarray(_to_uint8(image)).save(Path(example_dir) / f"{cond}.png")
            log(f"[{model} {i + 1}/{len(cases)}] {case.id}")
    return rows


def write_csv(rows: list[dict], path) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows([{k: ("" if v is None else v) for k, v in r.items()} for r in rows])


def write_summary(rows: list[dict], out: Path, title: str, notes: str = "") -> None:
    table = report.metrics_table(rows)
    report.plot_balanced_accuracy(table, out / "balanced_accuracy.png")
    cases = {r["case"]: r["truth"] for r in rows}
    text = [f"# {title}", "", f"Question: *{QUESTION}*", "",
            f"{len(cases)} X-rays ({sum(cases.values())} TB, {len(cases) - sum(cases.values())} normal). "
            "Balanced accuracy = mean of sensitivity and specificity; CI = 95% bootstrap over X-rays; "
            "p_vs_original = exact McNemar test against the original images (same model, same X-rays). "
            "Unparsed answers count as wrong.", ""]
    if notes:
        text += [notes, ""]
    text += [report.to_markdown(table), "", "![balanced accuracy](balanced_accuracy.png)", ""]
    (out / "summary.md").write_text("\n".join(text))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--split", default="dev", choices=["dev", "test"], help="choose techniques on dev, report on test")
    ap.add_argument("--limit", type=int, default=None, help="first N X-rays (smoke runs)")
    ap.add_argument("--data", default=data.ROOT)
    ap.add_argument("--out", default=None, help="default: results/tb/<split>")
    args = ap.parse_args()
    out = Path(args.out or f"results/tb/{args.split}")
    (out / "examples").mkdir(parents=True, exist_ok=True)
    cases = data.load(args.data, args.split)[: args.limit]
    rows = run(cases, args.models, args.conditions, example_dir=out / "examples", log=print)
    write_csv(rows, out / "answers.csv")
    write_summary(rows, out, f"TB screening on chest X-rays ({args.split} split)")
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
