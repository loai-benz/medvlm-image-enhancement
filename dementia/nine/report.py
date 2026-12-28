"""Paired participant-level results from one generated label per condition."""
import csv
import math
import io

import numpy as np

from dementia.nine.conditions import FAMILIES
from dementia.stats import auroc, boot_auroc, boot_weights, ci, holm
from medvlm.metrics import binary_metrics, mcnemar_exact


def select(rows, families=FAMILIES, metric="ba"):
    direct = [r for r in rows if r["reference"] == "original"]
    by_name = {r["condition"]: r for r in direct}
    if len(direct) != len(by_name) or set(by_name) != {k for names in families.values() for k in names}:
        raise ValueError("Need all 26 paired development comparisons exactly once")
    for r in direct:
        if int(r["n"]) != 66 or not 0 <= float(r[metric]) <= 1:
            raise ValueError("Invalid development cohort or ranking score")
    picks = {}
    for family, names in families.items():
        best = max(float(by_name[k][metric]) for k in names)
        ties = [k for k in names if math.isclose(float(by_name[k][metric]), best, abs_tol=1e-12)]
        picks[family] = {"pick": ties[0], "tied_at_top": ties, ("balanced_accuracy" if metric == "ba" else metric): best}
    return picks


def summarize(truth, predictions, reps=10000, scores=None):
    ids = sorted(truth)
    y = np.array([truth[key] for key in ids], dtype=bool)
    if len(set(y)) != 2 or "original" not in predictions:
        raise ValueError("Both classes and an original baseline are required")
    weights = boot_weights(y, reps, seed=42)
    rows, correct, samples, parsed = [], {}, {}, {}
    auc_samples = {}
    if scores is not None and scores.keys() != predictions.keys():
        raise ValueError("Score condition mismatch")
    for name, by_id in predictions.items():
        if by_id.keys() != truth.keys():
            raise ValueError("Participant mismatch or missing responses")
        pred = [by_id[key] for key in ids]
        metrics = binary_metrics(y, pred)
        ok = np.array([p is not None and p == label for p, label in zip(pred, y)])
        correct[name] = ok
        valid = parsed[name] = np.array([v is not None for v in pred])
        samples[name] = (weights[0] @ ok[y] / y.sum() + weights[1] @ ok[~y] / (~y).sum()) / 2
        low, high = ci(samples[name])
        rows.append(dict(condition=name, n=len(ids), positives=int(y.sum()), ba=metrics["balanced_accuracy"],
                         ba_low=low, ba_high=high, sensitivity=metrics["sensitivity"],
                         specificity=metrics["specificity"], parsed=metrics["parsed"],
                         unparsed_positive=int((~valid & y).sum()), unparsed_negative=int((~valid & ~y).sum()),
                         predicted_positive=pred.count(True), predicted_negative=pred.count(False),
                         constant=len(set(pred)) == 1))

        if scores is not None:
            if scores[name].keys() != truth.keys():
                raise ValueError("Score participant mismatch")
            values = [scores[name][key] for key in ids]
            available = [v for v in values if v is not None]
            if not all(math.isfinite(v) for v in available):
                raise ValueError("Nonfinite score")
            rows[-1].update(score_n=len(available), score_unique=len(set(available)))
            if len(available) == len(y):
                draws = auc_samples[name] = boot_auroc(y, np.array(values), weights)
                lo, hi = ci(draws)
                rows[-1].update(auroc=auroc(y, values), auroc_low=lo, auroc_high=hi)

    by_condition = {r["condition"]: r for r in rows}

    def compare(name, ref):
        a, b = correct[name], correct[ref]
        delta = a.astype(int) - b.astype(int)
        low, high = ci(100 * (samples[name] - samples[ref]))
        valid = parsed[name] & parsed[ref]
        effect = dict(reference=ref, delta_pp=float(50 * (delta[y].mean() + delta[~y].mean())),
                    low_pp=low, high_pp=high, collapsed_interval=low == high,
                    corrected=int((a & ~b).sum()), lost=int((~a & b).sum()),
                    valid_label_flips=int((valid & (a != b)).sum()),
                    became_parsed=int((parsed[name] & ~parsed[ref]).sum()),
                    became_unparsed=int((~parsed[name] & parsed[ref]).sum()),
                    p_accuracy=mcnemar_exact(a, b))
        both_pos, both_neg = valid & y, valid & ~y
        effect.update(readable_n=int(valid.sum()), readable_positive=int(both_pos.sum()),
                      readable_negative=int(both_neg.sum()), readable_corrected=int((valid & a & ~b).sum()),
                      readable_lost=int((valid & b & ~a).sum()),
                      corrected_by_parsing=int((a & ~parsed[ref]).sum()),
                      lost_by_parsing=int((b & ~parsed[name]).sum()))
        if both_pos.any() and both_neg.any():
            def ba(correct):
                return float((correct[both_pos].mean()+correct[both_neg].mean())/2)
            effect.update(readable_reference_ba=ba(b), readable_ba=ba(a),
                          readable_delta_pp=100*(ba(a)-ba(b)))
        if name in auc_samples and ref in auc_samples:
            lo, hi = ci(auc_samples[name] - auc_samples[ref])
            effect.update(auroc_delta=by_condition[name]["auroc"]-by_condition[ref]["auroc"],
                          auroc_delta_low=lo, auroc_delta_high=hi)
        return effect

    comparisons = [row for row in rows if row["condition"] != "original"]
    for row in comparisons:
        row.update(compare(row["condition"], "original"))
        level = 1 - .05 / len(comparisons)
        lo, hi = ci(100 * (samples[row["condition"]] - samples["original"]), level=level)
        row.update(family_level=level, family_low_pp=lo, family_high_pp=hi)
    for row, adjusted in zip(comparisons, holm([r["p_accuracy"] for r in comparisons])):
        row["holm_accuracy"] = adjusted
    secondary = []
    for name, ref in (("normalize", "upright"), ("A_prepared", "normalize"),
                      ("smooth_clahe_mild_brain", "smooth"), ("crop_smooth", "crop_brain")):
        if {name, ref} <= correct.keys():
            effect = compare(name, ref)
            effect.pop("p_accuracy")
            secondary.append({"condition": name, **effect})
    return rows, secondary


def shortlist(stage, rows, metric="ba"):
    candidates = [r for r in rows if r["condition"] != "original"]
    if stage in ("dev", "internal"):
        if metric not in ("ba", "auroc") or any(metric not in r or not 0 <= r[metric] <= 1 for r in rows):
            raise ValueError("Incomplete locked ranking metric. No imputation or fallback selection.")
    if stage == "dev":
        picks = select(candidates, FAMILIES, metric)
        return {"metric": metric, "names": [picks[k]["pick"] for k in FAMILIES], "families": picks}
    if stage == "internal":
        if len(candidates) != 5:
            raise ValueError("Expected five family representatives")
        # Input order is the fixed family order. Stable sort breaks exact ties.
        ranked = sorted(candidates, key=lambda r: -round(r[metric], 12))
        return {"metric": metric, "names": [r["condition"] for r in ranked[:2]],
                "ranking": [[r["condition"], r[metric]] for r in ranked]}
    return {}


def table(rows):
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def plot(rows, target):
    from matplotlib.figure import Figure
    effects = [r for r in rows if "delta_pp" in r]
    fig = Figure(figsize=(9, max(3, 1.8 + len(effects) * .32)), layout="constrained")
    ax = fig.subplots()
    ax.axvline(0, color="#555555", linewidth=1)
    for i, row in enumerate(effects):
        ax.plot([row["family_low_pp"], row["family_high_pp"]], [i, i], color="#5B798D")
        ax.scatter(row["delta_pp"], i, color="#005E71" if row["delta_pp"] >= 0 else "#A74625")
    ax.set_yticks(range(len(effects)), [r["condition"] for r in effects])
    ax.invert_yaxis()
    ax.set_xlabel("Balanced accuracy change from original (percentage points)")
    ax.set_title("Paired differences with Bonferroni intervals (95% per stage)")
    fig.savefig(target, dpi=160)


def examples(images, predictions, truth, target):
    """Private montage for the first participant, chosen independently of outcomes."""
    from PIL import Image, ImageDraw, ImageFont
    words = {True: "Demented", False: "Non-demented", None: "Unparsed"}
    width, height, columns = 320, 310, min(4, len(images))
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, 46 + rows * height), "#13181d")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text((12, 12), f"Matched slice 5 of 9    |    Nine-slice predictions    |    Study label: {words[truth]}",
              fill="white", font=font)
    for index, (name, pixels) in enumerate(images.items()):
        x, y = index % columns * width, 46 + index // columns * height
        tile = Image.fromarray(pixels)
        tile.thumbnail((width-16, height-58))
        canvas.paste(tile, (x+(width-tile.width)//2, y+(height-58-tile.height)//2))
        draw.text((x+12, y+height-49), name, fill="white", font=font)
        draw.text((x+12, y+height-27), words[predictions[name]], fill="#91d5ed", font=font)
    canvas.save(target)
