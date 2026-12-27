"""Side experiment: does enhancement also help a general VLM, one without medical training?
Protocol: docs/tb.md, "Four other models". Answers are cached, so an interrupted run resumes.

    uv run python -m scripts.run_general_vlm --model qwen2.5vl:7b --conditions original smooth_clahe_mild_lungs
"""
import argparse
import base64
import csv
import hashlib
import json
import math
import os
import urllib.request
from pathlib import Path

from medvlm.metrics import auroc, binary_metrics
from medvlm.vlm import ask_vlm, encode_png, parse_choice
from scripts.run_top_vlm import compare
from tb import data, lungs
from tb.conditions import CONDITIONS, LABELS, QUESTION

CACHE = Path("cache/vlm_letters")
OUT = Path("results/tb/general_vlm")
# arXiv 2611.01631, "Prompt and readout"
SYSTEM = ("You are a medical decision model. Read the input and answer the question with the single letter of the best option. "
          "Output only the letter.")
ORDERS = (("TB", "Normal"), ("Normal", "TB"))
FREE = ("original", "smooth_clahe_mild_lungs")  # also get the proposal's question; it doubles the time per image


def letter_prompt(order: tuple[str, str]) -> str:
    return ("The input is a frontal chest X-ray.\nDoes this chest X-ray show signs of tuberculosis?\n"
            f"A. {order[0]}\nB. {order[1]}\nAnswer with one letter.")


def top_tokens(png: bytes, prompt: str, model: str) -> list[dict]:
    """The 20 most likely first answer tokens, as [{"token", "logprob"}].

    Ollama returns no probabilities when the model's first choice is to say nothing. The probabilities do not depend on the
    temperature, so we then ask again with a random first token until one is drawn that is not the end of the answer."""
    key = hashlib.sha256(b"\0".join([model.encode(), SYSTEM.encode(), prompt.encode(), png])).hexdigest()
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    body = {"model": model, "system": SYSTEM, "prompt": prompt, "images": [base64.b64encode(png).decode()], "stream": False,
            "logprobs": True, "top_logprobs": 20}
    for seed in range(50):
        body["options"] = {"temperature": 1 if seed else 0, "seed": seed, "num_predict": 1}
        req = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            answer = json.loads(resp.read())
        if answer.get("logprobs"):
            break
    else:
        raise RuntimeError(f"{model} gave 50 empty answers")
    top = [{"token": t["token"], "logprob": t["logprob"]} for t in answer["logprobs"][0]["top_logprobs"]]
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(top))
    return top


def p_tb(top: list[dict], order: tuple[str, str]) -> float:
    """Probability of the TB letter against both letters; 0.5 if neither letter is among the tokens."""
    best = {}
    for t in top:
        letter = t["token"].strip(" \n.():*").upper()
        if letter in ("A", "B"):
            best[letter] = max(best.get(letter, 0.0), math.exp(t["logprob"]))
    total = sum(best.values())
    return best.get("AB"[order.index("TB")], 0.0) / total if total else 0.5


def prepare(path: Path, conditions):
    """One X-ray at a time: the model is slow, so preparing ahead only fills the memory."""
    case = data.load_shenzhen(path)  # both sets use the same file naming, and both get automatic masks
    case.lung_mask = lungs.segment(case.image)  # None (failed) -> the conditions use the whole image
    return case.id, case.tb, {c: CONDITIONS[c](case) for c in conditions}


def table(rows: list[dict]) -> str:
    lines = ["| Condition | AUROC | Difference to original [95% CI] | Forced choice: BA | sens. | spec. | Free answer: BA | unparsed |",
             "|---|---|---|---|---|---|---|---|"]
    stats = []
    for c in dict.fromkeys(r["condition"] for r in rows):
        rs = [r for r in rows if r["condition"] == c]
        truth = [r["truth"] for r in rs]
        stats.append((auroc(truth, [r["score"] for r in rs]), c, binary_metrics(truth, [r["score"] > 0.5 for r in rs]),
                      f"{binary_metrics(truth, [r['pred'] for r in rs])['balanced_accuracy']:.3f} | {sum(r['pred'] is None for r in rs)}"
                      if rs[0]["answer"] is not None else "– | –"))
    for a, c, m, free in sorted(stats, key=lambda s: (s[1] != "original", -s[0])):
        d, (lo, hi) = compare(rows, c)
        delta = "–" if c == "original" else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(f"| {c} | {a:.3f} | {delta} | {m['balanced_accuracy']:.3f} | {m['sensitivity']:.3f} | {m['specificity']:.3f} | "
                     f"{free} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Ollama name, e.g. qwen2.5vl:7b")
    ap.add_argument("--set", default="montgomery", choices=["montgomery", "shenzhen"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None, help="first N X-rays (smoke run: prints, writes nothing)")
    args = ap.parse_args()
    items, rows = (data.shenzhen_files() if args.set == "shenzhen" else data.montgomery_files())[: args.limit], []
    for i, path in enumerate(items):
        case, tb, images = prepare(path, args.conditions)
        for c, image in images.items():
            png = encode_png(image)
            ps = [p_tb(top_tokens(png, letter_prompt(o), args.model), o) for o in ORDERS]
            answer = ask_vlm(image, QUESTION, model=args.model) if c in FREE else None
            rows.append({"case": case, "condition": c, "truth": tb, "score": sum(ps) / 2, "p_tb_first": ps[0],
                         "p_tb_second": ps[1], "pred": parse_choice(answer or "", LABELS), "answer": answer})
        print(f"[{i + 1}/{len(items)}] {case}", flush=True)
    if args.limit:
        print(*rows, sep="\n")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{args.model.replace(':', '-')}_{args.set}"
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows([{k: "" if v is None else v for k, v in r.items()} for r in rows])
    text = f"# {args.model} on {args.set}, {len(items)} X-rays\n\nRules: docs/tb.md, \"Four other models\".\n\n{table(rows)}\n"
    (OUT / f"{name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
