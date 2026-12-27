"""External test with AUTOMATIC lung masks (protocol: docs/tb.md, "Confirming on Shenzhen").

--set shenzhen: the 662 Shenzhen X-rays. --set montgomery: control, the 138 Montgomery X-rays with automatic
instead of manual masks. Answers are cached, so an interrupted run resumes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from medvlm.metrics import binary_metrics, bootstrap_ci
from medvlm.vlm import DEFAULT_MODEL
from scripts.run_tb import run, write_csv, write_summary
from tb import data, lungs

CONDITIONS = ("original", "lung_window", "smooth_clahe_mild_lungs")
OUT = {"shenzhen": "results/tb/shenzhen", "montgomery": "results/tb/montgomery_auto_masks"}


def one_case(case: data.Case, backend=None) -> list[dict]:
    case.lung_mask = lungs.segment(case.image)  # None (failed) -> the conditions use the whole image
    rows = run([case], [DEFAULT_MODEL], CONDITIONS, backend=backend)
    return [{**r, "mask_ok": case.lung_mask is not None} for r in rows]


def _shenzhen_case(path: Path) -> list[dict]:
    return one_case(data.load_shenzhen(path))


def ba_difference(rows: list[dict], condition: str) -> tuple[float, tuple[float, float]]:
    """Balanced accuracy of `condition` minus `original`, with a paired bootstrap CI over X-rays."""
    pred = {c: {r["case"]: r["pred"] for r in rows if r["condition"] == c} for c in ("original", condition)}
    truth = {r["case"]: r["truth"] for r in rows}
    ids = sorted(truth)

    def diff(idx):
        t = [truth[ids[i]] for i in idx]
        a, b = (binary_metrics(t, [pred[c][ids[i]] for i in idx])["balanced_accuracy"] for c in ("original", condition))
        return b - a

    return diff(range(len(ids))), bootstrap_ci(len(ids), diff)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="shenzhen", choices=list(OUT))
    ap.add_argument("--limit", type=int, default=None, help="first N X-rays (smoke runs; pass --out too)")
    ap.add_argument("--workers", type=int, default=3, help="image-processing processes; Ollama still answers in turn")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or OUT[args.set])
    out.mkdir(parents=True, exist_ok=True)
    if args.set == "shenzhen":
        work, items = _shenzhen_case, data.shenzhen_files()[: args.limit]
    else:
        work, items = one_case, (data.load(split="dev") + data.load(split="test"))[: args.limit]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(work, items)):
            rows += r
            print(f"[{i + 1}/{len(items)}] {r[0]['case']}", flush=True)
    failed = [r for r in rows if r["answer"].startswith("ERROR")]
    if failed:  # answers so far are cached: a rerun only repeats the failed calls
        raise SystemExit(f"{len(failed)} model calls failed, e.g. {failed[0]['answer']} - run again; nothing was written")
    write_csv(rows, out / "answers.csv")
    n_bad = len({r["case"] for r in rows if not r["mask_ok"]})
    notes = [f"Automatic lung masks (`tb/lungs.py`); segmentation failed on {n_bad} X-rays (whole image used).", ""]
    for c in CONDITIONS[1:]:
        d, (lo, hi) = ba_difference(rows, c)
        notes.append(f"- `{c}` minus `original`: balanced accuracy {d:+.3f}, 95% paired bootstrap CI [{lo:+.3f}, {hi:+.3f}]")
    write_summary(rows, out, f"TB screening, automatic lung masks ({args.set})", "\n".join(notes))
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
