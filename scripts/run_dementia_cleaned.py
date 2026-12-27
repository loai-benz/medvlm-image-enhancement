"""The cleaned brain MRI pipeline on OASIS-1, step by step. Every step can be repeated; finished model answers are cached.

    uv run python -m scripts.run_dementia_cleaned prepare                          # images and measurements (CPU)
    uv run python -m scripts.run_dementia_cleaned score medgemma short|mri|mri9    # needs scripts/start_llama_server.sh
    uv run python -m scripts.run_dementia_cleaned score qwen|openclip|biomedclip
    uv run python -m scripts.run_dementia_cleaned evaluate

`score` first scores the 66 people used to choose, picks the best enhancement, and then scores only the prepared image,
the main test and that pick on the 100 test people. Per-person files stay in cache/ (never in git); the group-level
tables go to results/dementia/.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dementia import data, evaluate as E, measure as M, medgemma, other_models, prepare as P

OUT = Path("results/dementia")
SCORES = P.CACHE / "scores"


def labels(split: str) -> np.ndarray:
    clinical = data.load_clinical(data.ROOT / data.CLINICAL_CSV)
    return np.array([clinical[i].demented for i in data.split_ids()[split]])


def prepare() -> None:
    ids, files = data.split_ids(), data.index_slices(data.ROOT / data.IMAGES_DIR)
    M.build_template([files[i] for i in ids["dev"]])  # from the 66 people only
    for split in ("dev", "test"):
        sources = [files[i] for i in ids[split]]
        M.measure_group(split, ids[split], sources)
        P.write_images(split, sources, [r["level_shift"] for r in M.read(split)])
        print("prepared", split, len(sources), "people", flush=True)


def _file(model: str, split: str, version: str, setup: str) -> Path:
    return SCORES / f"{model}_{setup}_{split}_{version}.npz"


def load(model: str, split: str, version: str, setup: str = "short") -> tuple[np.ndarray, np.ndarray]:
    """(one score per person: the mean over the slices, MedGemma's own answers people x questions)."""
    z = np.load(_file(model, split, version, setup))
    return np.nanmean(z["score"], axis=1), z["vote"]


def _run(model: str, split: str, versions, setup: str) -> None:
    todo = [v for v in versions if not _file(model, split, v, setup).exists()]
    if not todo:
        return
    SCORES.mkdir(parents=True, exist_ok=True)
    if model == "medgemma":
        for v in todo:
            score, vote = medgemma.score_group(split, v, setup)
            np.savez(_file(model, split, v, setup), score=score, vote=vote)
    else:
        for v, score in other_models.score_group(model, split, todo).items():
            np.savez(_file(model, split, v, setup), score=score, vote=np.full(score.shape, np.nan))


def _choose(model: str) -> dict:
    return E.choose(labels("dev"), {v: load(model, "dev", v)[0] for v in E.VERSIONS})


def score(model: str, setup: str) -> None:
    if setup == "short":
        _run(model, "dev", E.VERSIONS, setup)
        _run(model, "test", E.to_test(_choose(model)["pick"]), setup)
    else:  # MedGemma's best setups on the 66 people, and the same setups without enhancement
        versions = [v for v, s in E.SETUPS.values() if s == setup]
        for split in ("dev", "test"):
            _run(model, split, versions, setup)


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="")
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print("wrote", OUT / name)


def evaluate() -> None:
    y_dev, y = labels("dev"), labels("test")
    write("measurements.csv", E.measurements(y_dev, y, M.read("dev"), M.read("test")))
    write("image_quality.csv", E.image_quality())
    models = [m for m in ("medgemma", *other_models.MODELS) if all(_file(m, "dev", v, "short").exists() for v in E.VERSIONS)]
    if "medgemma" not in models:
        raise SystemExit("no MedGemma scores yet: run the step 'score medgemma short' first")
    write("choose_66.csv", E.development(y_dev, {v: load("medgemma", "dev", v)[0] for v in E.VERSIONS}))
    picks = {m: _choose(m) for m in models}
    (OUT / "choose_66_models.json").write_text(json.dumps(picks, indent=1))
    test = {m: {v: load(m, "test", v)[0] for v in E.to_test(p["pick"])} for m, p in picks.items()}
    votes = {v: load("medgemma", "test", v)[1] for v in test["medgemma"]}
    write("test_100_models.csv", E.test_models(y, picks, test, votes))
    if all(_file("medgemma", "test", *s).exists() for s in E.SETUPS.values()):
        dev, new = ({k: load("medgemma", split, *s) for k, s in E.SETUPS.items()} for split in ("dev", "test"))
        write("test_100_setups.csv", E.test_setups(y_dev, y, {k: v[0] for k, v in dev.items()}, {k: v[0] for k, v in new.items()}, {k: v[1] for k, v in new.items()}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "score", "evaluate"])
    ap.add_argument("model", nargs="?", choices=["medgemma", *other_models.MODELS], default="medgemma")
    ap.add_argument("setup", nargs="?", choices=list(medgemma.SETUPS), default="short")
    a = ap.parse_args()
    if a.step == "score" and a.model != "medgemma" and a.setup != "short":
        ap.error("the other models are only asked the short question")
    {"prepare": prepare, "evaluate": evaluate}.get(a.step, lambda: score(a.model, a.setup))()


if __name__ == "__main__":
    main()
