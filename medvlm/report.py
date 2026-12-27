"""Result tables (balanced accuracy with 95% bootstrap CI, McNemar test against `original`), Markdown, bar chart."""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from medvlm.metrics import binary_metrics, bootstrap_ci, mcnemar_exact  # noqa: E402


def _correct(rows: list[dict]) -> list[bool]:
    return [r["pred"] is not None and r["pred"] == r["truth"] for r in rows]


BASELINE = "original"


def metrics_table(rows: list[dict], families: dict[str, str] | None = None) -> list[dict]:
    """One row per (model, condition). Each condition is compared with the original images: same model, same cases.
    `rows` need: case, model, condition, truth (bool), pred (bool or None)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["condition"]), []).append(r)
    table = []
    for (model, cond), sub in groups.items():
        sub = sorted(sub, key=lambda r: r["case"])
        base = sorted(groups.get((model, BASELINE), []), key=lambda r: r["case"])
        paired = cond != BASELINE and [r["case"] for r in base] == [r["case"] for r in sub]
        truth, pred = [r["truth"] for r in sub], [r["pred"] for r in sub]
        m = binary_metrics(truth, pred)
        base_ba = binary_metrics([r["truth"] for r in base], [r["pred"] for r in base])["balanced_accuracy"] if paired else math.nan
        ci = bootstrap_ci(len(sub), lambda i: binary_metrics([truth[j] for j in i], [pred[j] for j in i])["balanced_accuracy"])
        row = {"model": model, "condition": cond}
        if families is not None:
            row["family"] = families.get(cond, "")
        row.update({
            "n": len(sub),
            "balanced_accuracy": m["balanced_accuracy"],
            f"delta_vs_{BASELINE}": m["balanced_accuracy"] - base_ba if paired else math.nan,
            "ci": ci,
            "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "accuracy": m["accuracy"],
            f"p_vs_{BASELINE}": mcnemar_exact(_correct(base), _correct(sub)) if paired else math.nan,
            "parsed": m["parsed"],
        })
        table.append(row)
    return table


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, tuple):
        return f"[{v[0]:.3f}, {v[1]:.3f}]"
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.3f}"
    return str(v)


def to_markdown(table: list[dict], columns: list[str] | None = None) -> str:
    columns = columns or list(dict.fromkeys(k for r in table for k in r))
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |" for r in table]
    return "\n".join(lines)


def plot_balanced_accuracy(table: list[dict], path, title: str = "Balanced accuracy by condition (95% CI)") -> None:
    """One bar group per model; the dashed line is chance (0.5)."""
    models = list(dict.fromkeys(r["model"] for r in table))
    conds = list(dict.fromkeys(r["condition"] for r in table))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(conds) + 2), 4.5))
    for k, model in enumerate(models):
        rs = {r["condition"]: r for r in table if r["model"] == model}
        vals = np.array([rs[c]["balanced_accuracy"] if c in rs else np.nan for c in conds], float)
        lo = np.array([rs[c]["ci"][0] if c in rs else np.nan for c in conds], float)
        hi = np.array([rs[c]["ci"][1] if c in rs else np.nan for c in conds], float)
        x = np.arange(len(conds)) + (k - (len(models) - 1) / 2) * width
        ax.bar(x, vals, width, label=model, yerr=[np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)], capsize=3)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--", label="chance")
    rot = 35 if len(conds) > 4 else 0
    ax.set_xticks(np.arange(len(conds)), conds, rotation=rot, ha="right" if rot else "center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("balanced accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
