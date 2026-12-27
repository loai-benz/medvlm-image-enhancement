"""Applies the rules of docs/tb.md, "Four other models", to the scores written by scripts/run_top_vlm.py:
the pick comes from Montgomery only, then two primary comparisons per model on Shenzhen (97.5% paired bootstrap CIs)."""
import csv
from pathlib import Path

from medvlm.metrics import auroc
from scripts.run_top_vlm import MODELS, compare

OUT = Path("results/tb")
FIXED = "smooth_clahe_mild_lungs"  # the technique confirmed with MedGemma


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{**r, "truth": r["truth"] == "True", "score": float(r["score"])} for r in csv.DictReader(f)]


def areas(rows: list[dict]) -> dict[str, float]:
    return {c: auroc(*zip(*((r["truth"], r["score"]) for r in rows if r["condition"] == c)))
            for c in dict.fromkeys(r["condition"] for r in rows)}


def pick(montgomery: list[dict]) -> str:
    a = areas(montgomery)
    return max((c for c in a if c != "original"), key=a.get)


def report(name: str, montgomery: list[dict], shenzhen: list[dict]) -> str:
    best, a, published = pick(montgomery), areas(shenzhen), MODELS[name]["shenzhen"]
    base = a["original"]
    lines = [f"## {name}", "", f"Shenzhen, original images: AUROC {base:.3f} (published {published:.3f}). Montgomery pick: `{best}`.", "",
             "| Primary comparison | AUROC | Difference to original [97.5% CI] | Confirmed gain |", "|---|---|---|---|"]
    for c in dict.fromkeys((FIXED, best)):
        d, (lo, hi) = compare(shenzhen, c, alpha=0.025)
        lines.append(f"| {c} | {a[c]:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {'yes' if lo > 0 else 'no'} |")
    others = [c for c in a if c not in ("original", FIXED, best)]
    lines += ["", f"Exploratory: {sum(a[c] > base for c in others)} of the other {len(others)} techniques have a higher AUROC than the original images."]
    return "\n".join(lines)


def main() -> None:
    done = [m for m in MODELS if all((OUT / m / f"{s}.csv").exists() for s in ("montgomery", "shenzhen"))]
    text = "# Our enhanced images on the best published VLMs, and on a general one (OpenCLIP)\n\n" + "\n\n".join(
        report(m, load(OUT / m / "montgomery.csv"), load(OUT / m / "shenzhen.csv")) for m in done) + "\n"
    (OUT / "top_vlm_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
