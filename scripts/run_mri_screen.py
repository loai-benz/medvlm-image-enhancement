"""Exploratory nine-slice comparisons on OASIS-1 development examples only.

This is separate from the gated Ollama study. Write only group statistics to stdout.
"""
import argparse
import csv
import itertools
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

from dementia import data as oasis, medgemma, other_models, stats
from dementia.nine import data, ollama
from dementia.nine.conditions import CONDITIONS
from mri_examples import MRIExamples
from scripts.prepare_mri_examples import select_examples


def select_ten(dev, demo):
    """Keep the three demonstration cases, then sample to five per class."""
    by_key = {case.key: case for case in dev}
    if len(dev) != 66 or len(by_key) != 66 or len(set(demo)) != 3 or len(demo) != 3:
        raise ValueError("Expected 66 distinct development cases and three distinct examples")
    selected = [by_key[key] for key in demo]
    rng = random.Random(42)
    for positive in (False, True):
        need = 5 - sum(case.positive == positive for case in selected)
        pool = [case for case in dev if case.positive == positive and case.key not in demo]
        selected.extend(rng.sample(pool, need))
    return selected


def clip_cases(root):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        dev = data.oasis1(work, root)["dev"]
        demo = [case.key for _, case, _, _ in select_examples(root, work)]
        return select_ten(dev, demo[:3])


def paired_p(y, original, processed):
    """Exact two-sided test over swaps of the two scores within each person."""
    swap = np.array(list(itertools.product((False, True), repeat=len(y))))
    left = np.where(swap, processed, original)
    right = np.where(swap, original, processed)
    changes = stats._batch_auroc(y, right) - stats._batch_auroc(y, left)
    observed = abs(stats.auroc(y, processed) - stats.auroc(y, original))
    return float((np.abs(changes) >= observed - 1e-12).mean())


def clip_rows(model, truth, scores):
    y = np.asarray(truth, bool)
    if y.shape != (10,) or y.sum() != 5 or set(scores) != set(CONDITIONS):
        raise ValueError("Expected all 27 conditions on five people per class")
    weights = stats.boot_weights(y, reps=10000, seed=42)
    rows = []
    for name in CONDITIONS:
        slices = np.asarray(scores[name], float)
        if slices.shape != (10, 9) or not np.isfinite(slices).all():
            raise ValueError("Missing or invalid slice scores")
        values = slices.mean(axis=1)
        pred = values > 0
        ok = pred == y
        ba = (ok[y].mean() + ok[~y].mean()) / 2
        auc = stats.auroc(y, values)
        draws = stats.boot_auroc(y, values, weights)
        if name == "original":
            original, base_auc, base_ba, base_ok, base_draws = values, auc, ba, ok, draws
        low, high = stats.ci(draws - base_draws)
        rows.append(dict(
            model=model, condition=name, n=len(y), auroc=auc, change_auroc=round(auc - base_auc, 4),
            delta_low_95=round(low, 5), delta_high_95=round(high, 5),
            paired_p=None if name == "original" else paired_p(y, original, values), holm_p=None,
            balanced_accuracy_pct=round(100 * ba, 2), change_pp=round(100 * (ba - base_ba), 2),
            true_positives_of_5=int(ok[y].sum()), true_negatives_of_5=int(ok[~y].sum()),
            dementia_predictions=int(pred.sum()), non_dementia_predictions=int((~pred).sum()),
            corrected=int((ok & ~base_ok).sum()), lost=int((~ok & base_ok).sum()),
            majority_vote_ba_pct=round(100 * stats.majority(y, slices > 0)["ba"], 2)))
    adjusted = stats.holm([r["paired_p"] for r in rows[1:]])
    for row, p in zip(rows[1:], adjusted, strict=True):
        row["holm_p"] = p
    return rows


def run_clip(root):
    cases = clip_cases(root)
    stacks = [data.stacks(data.read(case), CONDITIONS) for case in cases]
    for name, model in (("openclip", "OpenCLIP"), ("biomedclip", "BiomedCLIP")):
        score = other_models.clip_batch(name)
        scores = {c: score(np.stack([stack[c] for stack in stacks])) for c in CONDITIONS}
        yield from clip_rows(model, [case.positive for case in cases], scores)
        del score


def chat_request(stack):
    body = ollama.request(stack)
    content = []
    for image, text in zip(body["images"], body["prompt"].split("[img]")[1:], strict=True):
        content.extend([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                        {"type": "text", "text": text}])
    return dict(temperature=0, cache_prompt=False, max_tokens=32, logprobs=True, top_logprobs=20,
                messages=[dict(role="user", content=content)])


def decode(response):
    choice = response["choices"][0]
    usage = response["usage"]
    if (choice["finish_reason"] != "stop" or usage["prompt_tokens"] < 2304
            or not 1 <= usage["completion_tokens"] <= 32
            or usage["prompt_tokens"] + usage["completion_tokens"] > 8192):
        raise ValueError("Incomplete nine-image request")
    token = choice["logprobs"]["content"][0]
    pair = ["D", "Non"]
    margin = ollama.margin({"alternatives": token["top_logprobs"]}, pair)
    if token["token"] not in pair or margin is None:
        raise ValueError("Cannot score both first-token alternatives")
    return ollama.parse(choice["message"]["content"]), margin


def medgemma_rows(pack, ask):
    cases = ("case_01", "case_02", "case_03")
    y = np.array([pack.examples[k]["cdr"] >= 0.5 for k in cases])
    if pack.conditions != CONDITIONS or y.tolist() != [False, True, True]:
        raise ValueError("Unexpected MRI example pack")
    for name in CONDITIONS:
        pairs = [decode(ask(chat_request(pack.load(k, name)))) for k in cases]
        pred, margins = map(np.asarray, zip(*pairs))
        ok = pred == y
        ba = 50 * (ok[y].mean() + ok[~y].mean())
        auc = stats.auroc(y, margins)
        if name == "original":
            base_pred, base_ok, base_ba, base_auc, base_scores = pred, ok, ba, auc, margins
        yield dict(condition=name, n=3, readable=sum(p is not None for p in pred),
                   correct=int(ok.sum()), demented=sum(p is not None and bool(p) for p in pred),
                   non_demented=sum(p is not None and not p for p in pred),
                   label_flips=sum(a != b for a, b in zip(pred, base_pred) if a is not None and b is not None),
                   corrected=int((ok & ~base_ok).sum()), lost=int((~ok & base_ok).sum()),
                   ba_pct=ba, change_pp=ba - base_ba, auroc=auc, auroc_change=auc - base_auc,
                   mean_signed_token_shift=round(float(np.mean((margins - base_scores) * np.where(y, 1, -1))), 6))


def run_medgemma(folder):
    identity = medgemma.identity()
    if (identity["n_ctx"] != 8192 or identity["chat_template"] != "659f0a7e34e23970"
            or identity["model"] != "sha256-a051c2bd4ab8d5b7f4df8eec344f2fdd603efb2d098da799dc16c95e9e8bc838"):
        raise ValueError("Expected the local nine-slice MedGemma model, template and context")

    def ask(body):
        if medgemma.identity() != identity:
            raise ValueError("Model server changed")
        return medgemma._post("/v1/chat/completions", body, timeout=1200)

    return medgemma_rows(MRIExamples(folder), ask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", choices=["clip", "medgemma"])
    parser.add_argument("--root", type=Path, default=oasis.ROOT)
    parser.add_argument("--examples", type=Path, default=Path("mri_examples"))
    args = parser.parse_args()
    rows = list(run_clip(args.root) if args.screen == "clip" else run_medgemma(args.examples))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
