"""Side experiments: do our enhanced images also help the best published VLMs (CheXficient, MedSigLIP) and a general one
(OpenCLIP)? Protocol: docs/tb.md, "Four other models". The weights are used as they are; only the image changes.

Needs PyTorch, which the project itself does not:
    uv run --with torch==2.15.0 --with timm==1.0.31 --with transformers==5.22.2 \
        --with sentencepiece --with protobuf python -m scripts.run_top_vlm \
        --model chexficient --set montgomery
The model files are read from cache/<model>/.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from medvlm.metrics import auroc, binary_metrics, bootstrap_ci
from tb import data, lungs
from tb.conditions import CONDITIONS

# arXiv 2609.21763: threshold for 95% sensitivity on TBX11K training (Table 14) and published AUROC (Table 4)
MODELS = {
    "chexficient": {"threshold": 0.032724, "montgomery": 0.969, "shenzhen": 0.950},
    "medsiglip": {"threshold": 0.225860, "montgomery": 0.976, "shenzhen": 0.907},
    "openclip": {"threshold": 0.606691, "montgomery": 0.610, "shenzhen": 0.623},  # laion/CLIP-ViT-B-32-laion2B-s34B-b79K
}
PROMPTS = {  # Table 3, "clinical" family
    True: ["a chest x-ray showing pulmonary tuberculosis", "a chest radiograph with tuberculosis",
           "a chest x-ray with findings compatible with tuberculosis",
           "a frontal chest radiograph showing active tuberculosis"],
    False: ["a normal chest x-ray without tuberculosis", "a chest radiograph with no evidence of tuberculosis",
            "a chest x-ray without pulmonary tuberculosis",
            "a frontal chest radiograph without signs of tuberculosis"],
}


def to_input(image: np.ndarray, cfg: dict) -> np.ndarray:
    """Resize as the model's own preprocessor_config.json says: short side + centre crop (CheXficient, OpenCLIP), or straight to
    a square (MedSigLIP). uint8 (size, size); normalisation happens in the scorer."""
    im = Image.fromarray((np.clip(image[..., 0], 0, 1) * 255).round().astype(np.uint8))
    if not cfg.get("do_center_crop"):
        return np.asarray(im.resize((cfg["size"]["width"], cfg["size"]["height"]), cfg["resample"]))
    size, (w, h) = cfg["crop_size"], im.size
    size = size if isinstance(size, int) else size["height"]
    k = size / min(w, h)
    w, h = max(size, int(w * k)), max(size, int(h * k))
    x, y = (w - size) // 2, (h - size) // 2
    return np.asarray(im.resize((w, h), cfg["resample"]).crop((x, y, x + size, y + size)))


def prepare(item, cfg: dict, conditions=None) -> tuple[str, bool, dict[str, np.ndarray]]:
    """`item` is a Shenzhen path or a Montgomery case; masks are automatic for both."""
    case = data.load_shenzhen(item) if isinstance(item, Path) else item
    case.lung_mask = lungs.segment(case.image)  # None (failed) -> the conditions use the whole image
    return case.id, case.tb, {c: to_input(CONDITIONS[c](case), cfg) for c in conditions or CONDITIONS}


def build_chexficient(state: dict):
    """The published architecture (DINOv2 ViT-B/14 + BERT + two linear projections) from standard libraries, so the
    repository's own Python code is not executed. Every weight must find its place."""
    import timm
    from torch import nn
    from transformers import BertConfig, BertModel

    model = nn.ModuleDict({
        "image_encoder": timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, img_size=378,
                                           num_classes=0, global_pool="token"),
        "text_encoder": BertModel(BertConfig(vocab_size=28996)),
        "image_projection": nn.Linear(768, 512),
        "text_projection": nn.Linear(768, 512),
    })
    state = {k.replace("_encoder.model.", "_encoder.").replace("_projection.projection.", "_projection."): v
             for k, v in state.items() if k != "logit_scale" and not k.endswith("mask_token")}
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_scorer(name: str, folder: Path, cfg: dict):
    """-> score(uint8 batch) = softmax weight of the TB prompts against the no-TB prompts, in [0, 1]."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer, BertTokenizerFast

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    unit = lambda v: v / v.norm(dim=-1, keepdim=True)
    mean, std = (np.array(cfg[k], np.float32)[:, None, None] for k in ("image_mean", "image_std"))
    if name == "chexficient":
        state = load_file(folder / "model.safetensors")
        model, scale = build_chexficient(state).to(device), float(state["logit_scale"].exp())
        tok = BertTokenizerFast.from_pretrained(folder)
        image = lambda x: model["image_projection"](model["image_encoder"](x))
        text = lambda t: model["text_projection"](  # the model reads the text at its last token
            model["text_encoder"](**tok(t, return_tensors="pt").to(device)).last_hidden_state[:, -1])
    elif name == "openclip":
        model = AutoModel.from_pretrained(folder).eval().to(device)
        scale, tok = float(model.logit_scale.exp()), AutoTokenizer.from_pretrained(folder)
        image = lambda x: model.visual_projection(model.vision_model(x).pooler_output)
        text = lambda t: model.text_projection(model.text_model(**tok(t, return_tensors="pt").to(device)).pooler_output)
    else:
        model = AutoModel.from_pretrained(folder).eval().to(device)
        scale, tok = float(model.logit_scale.exp()), AutoTokenizer.from_pretrained(folder)
        image = lambda x: model.vision_model(x).pooler_output
        text = lambda t: model.text_model(
            tok([t], padding="max_length", max_length=64, truncation=True, return_tensors="pt").input_ids.to(device)).pooler_output

    @torch.no_grad()
    def prototype(texts):
        return unit(unit(torch.cat([text(t) for t in texts])).mean(0))

    protos = torch.stack([prototype(PROMPTS[False]), prototype(PROMPTS[True])])

    @torch.no_grad()
    def score(batch: np.ndarray) -> np.ndarray:
        x = (batch[:, None].astype(np.float32) / 255 - mean) / std
        v = unit(image(torch.from_numpy(x).to(device)))
        return (scale * v @ protos.T).softmax(-1)[:, 1].cpu().numpy()

    return score


def compare(rows: list[dict], condition: str, alpha: float = 0.05) -> tuple[float, tuple[float, float]]:
    """AUROC of `condition` minus `original`, with a paired bootstrap CI over X-rays."""
    by = {c: {r["case"]: r for r in rows if r["condition"] == c} for c in ("original", condition)}
    ids = sorted(by["original"])
    t = np.array([by["original"][i]["truth"] for i in ids])
    a, b = (np.array([by[c][i]["score"] for i in ids]) for c in ("original", condition))
    diff = lambda idx: auroc(t[idx], b[idx]) - auroc(t[idx], a[idx])
    return diff(np.arange(len(ids))), bootstrap_ci(len(ids), diff, reps=2000, alpha=alpha)


def table(rows: list[dict], threshold: float) -> str:
    lines = ["| Condition | AUROC | Difference to original [95% CI] | Accuracy | Sensitivity | Specificity |",
             "|---|---|---|---|---|---|"]
    stats = []
    for c in dict.fromkeys(r["condition"] for r in rows):
        rs = [r for r in rows if r["condition"] == c]
        m = binary_metrics([r["truth"] for r in rs], [r["score"] >= threshold for r in rs])
        stats.append((auroc([r["truth"] for r in rs], [r["score"] for r in rs]), c, m))
    for a, c, m in sorted(stats, key=lambda s: -s[0]):
        d, (lo, hi) = compare(rows, c)
        delta = "–" if c == "original" else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lines.append(f"| {c} | {a:.3f} | {delta} | {m['accuracy']:.3f} | {m['sensitivity']:.3f} | {m['specificity']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--set", required=True, choices=["montgomery", "shenzhen"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    items = data.shenzhen_files() if args.set == "shenzhen" else data.montgomery_files()
    folder, out, info = Path("cache") / args.model, Path("results/tb") / args.model, MODELS[args.model]
    cfg = json.loads((folder / "preprocessor_config.json").read_text())
    score, rows = load_scorer(args.model, folder, cfg), []
    n = len(items)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (case, tb, images) in enumerate(pool.map(prepare, items, [cfg] * n, [args.conditions] * n, chunksize=4)):
            s = score(np.stack(list(images.values())))
            rows += [{"case": case, "condition": c, "truth": tb, "score": float(v)} for c, v in zip(images, s)]
            if (i + 1) % 50 == 0:
                print(f"[{i + 1}/{n}]", flush=True)
    base = auroc(*zip(*((r["truth"], r["score"]) for r in rows if r["condition"] == "original")))
    print(f"original: AUROC {base:.3f}, published {info[args.set]:.3f}")
    out.mkdir(parents=True, exist_ok=True)
    name = args.set if len(args.conditions) > 1 else f"{args.set}_{args.conditions[0]}"
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    if "original" in args.conditions:
        text = table(rows, info["threshold"])
        (out / f"{name}.md").write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
