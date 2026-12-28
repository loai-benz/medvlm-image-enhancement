"""Build the private OASIS-1 examples used by the desktop demo and exploratory nine-slice comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from dementia import data as oasis
from dementia.nine import data, matching
from dementia.nine.conditions import CONDITIONS, FAMILIES
from mri_examples import MRIExamples


def select_examples(root, work, dispatch=map):
    """Use the fixed development split and break ties in its deterministic order."""
    paths = data.index(root / oasis.IMAGES_DIR)
    table = oasis.load_clinical(root / oasis.CLINICAL_CSV)
    dev, test = oasis.stratified_participant_split({k: table[k] for k in table.keys() & paths.keys()})
    if (len(dev), len(test)) != (66, 100) or set(dev) & set(test):
        raise ValueError("Unexpected OASIS-1 split")
    if any(not set(matching.SOURCE) <= paths[k].keys() for k in dev):
        raise ValueError("Missing development slices")
    matches, match_id = matching.match(work, "dev", {k: paths[k] for k in dev}, dispatch)
    for i, cdr in enumerate((0, 0.5, 1, 2), 1):
        group = [k for k in dev if table[k].cdr == cdr]
        key = min(group, key=lambda k: (not matches[k]["covered"], matches[k]["boundary"]))
        meta = matches[key]
        levels = tuple(meta["levels"])
        case = data.Case(key, tuple(paths[key][j] for j in levels), table[key].demented,
                         levels, meta["shift"], match_id)
        yield f"case_{i:02d}", case, cdr, meta


def save_case(task):
    folder, name, case, cdr, meta = task
    raw = data.read(case)
    if len({im.tobytes() for im in raw}) != 9:
        raise ValueError("Repeated slice in example")
    stacks = data.stacks(raw.copy(), CONDITIONS)
    if not np.array_equal(raw, stacks["original"]):
        raise ValueError("Original pixels changed")
    specs = {}
    for method, stack in stacks.items():
        target = folder / name / method
        target.mkdir(parents=True)
        for j, image in enumerate(stack, 1):
            Image.fromarray(image).save(target / f"slice_{j:02d}.png", compress_level=3)
        specs[method] = dict(shape=list(stack.shape), sha256=hashlib.sha256(stack.tobytes()).hexdigest())
    return dict(id=name, cdr=cdr, reference="Demented" if case.positive else "Non-demented",
                boundary_adjusted=meta["boundary"], coverage_proxy_passed=meta["covered"], stacks=specs)


def prepare(root, target, workers):
    if target.exists():
        raise FileExistsError(f"Choose a new example directory instead of overwriting {target}")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".mri-build-") as tmp:
        work = Path(tmp)
        folder = work / "mri_examples"
        folder.mkdir(mode=0o700)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [(folder, *case) for case in select_examples(root, work, pool.map)]
            examples = list(pool.map(save_case, tasks))
        manifest = dict(version=1, dataset="OASIS-1", split="development", slices=9,
                        pattern="{id}/{condition}/slice_{position:02d}.png",
                        families=FAMILIES, conditions=CONDITIONS, examples=examples)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        pack = MRIExamples(folder)
        for case in pack.examples:
            for method in CONDITIONS:
                pack.load(case, method)
        folder.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=oasis.ROOT)
    parser.add_argument("--output", type=Path, default=Path("mri_examples"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    prepare(args.root, args.output, args.workers)
    print("Verified 972 grayscale PNGs. Keep this directory private.")
