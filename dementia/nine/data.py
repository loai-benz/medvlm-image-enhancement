"""Input inventory and native references for the nine-slice study only."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from dementia import data as oasis
from dementia.nine import matching
from dementia.nine.preparation import InvalidMask
from dementia.nine.conditions import render
from dementia.nine import clinical, convert
from dementia.nine.same import same_people

LEVELS = matching.TEMPLATE_LEVELS


@dataclass(frozen=True)
class Case:
    key: str
    files: tuple[Path, ...]
    positive: bool
    levels: tuple[int, ...] = LEVELS
    shift: int = 0
    matching_id: str = ""


def index(root):
    # Reject duplicate keys even when the source folders differ.
    records = {}
    for path in sorted(Path(root).rglob("*")):
        meta = oasis.parse_slice_filename(path)
        if not meta or meta["session"] != "MR1" or meta["scan"] != "mpr-1" or not path.is_file():
            continue
        person = records.setdefault(meta["subject_id"], {})
        level = meta["slice_idx"]
        if level in person:
            raise ValueError(f"Duplicate MR1 mpr-1 slice key at level {level}")
        person[level] = path
    return records


def oasis1(work, root=oasis.ROOT, dispatch=map):
    paths = index(root / oasis.IMAGES_DIR)
    table = oasis.load_clinical(root / oasis.CLINICAL_CSV)
    eligible = {key: table[key] for key in paths.keys() & table.keys()}
    folder_labels = {"non demented": 0, "very mild dementia": .5, "mild dementia": 1, "moderate dementia": 2}
    for key, record in eligible.items():
        for path in paths[key].values():
            expected = folder_labels.get(" ".join(path.parent.name.lower().split()))
            if expected is not None and expected != record.cdr:
                raise ValueError("Resolve image folder and clinical CDR discrepancies")
    splits = {}
    dev, internal = oasis.stratified_participant_split(eligible)
    if set(dev) & set(internal) or (len(dev), len(internal)) != (66, 100):
        raise ValueError("Unexpected OASIS-1 split")
    for stage, keys in (("dev", dev), ("internal", internal)):
        if any(not set(matching.SOURCE) <= paths[k].keys() for k in keys):
            raise ValueError("Missing axial slice for matching")
        matches, match_id = matching.match(work, stage, {k: paths[k] for k in keys}, dispatch)
        cases = []
        for k in keys:
            indices = tuple(matches[k]["levels"])
            if eligible[k].cdr not in (0, .5, 1, 2, 3):
                raise ValueError("Unexpected CDR")
            cases.append(Case(k, tuple(paths[k][i] for i in indices), eligible[k].demented,
                              indices, matches[k]["shift"], match_id))
        splits[stage] = cases
    return splits


def followup_sources():
    matches = same_people()
    excluded = set().union(*matches.values())
    table = clinical.diagnoses()
    if len(table) != 150 or len(excluded) != 117:
        raise ValueError("Unexpected OASIS-2 overlap audit, investigate before scoring")
    cases = []
    for visit, record in sorted(table.items()):
        if visit[:9] in excluded:
            continue
        if record["age"] < 60 or record["cdr"] not in (0, .5, 1, 2, 3):
            raise ValueError("Unexpected OASIS-2 age or first-visit CDR")
        img = Path("data/oasis2/scans") / visit / "RAW/mpr-1.nifti.img"
        cases.append(Case(visit, (img,), record["cdr"] >= .5))
    if len(cases) != 33:
        raise ValueError("Follow-up inventory differs from the overlap audit")
    return cases


def oasis2(work, dispatch=map):
    sources = followup_sources()
    matches, match_id = matching.match(work, "followup", {c.key: c.files[0] for c in sources}, dispatch)
    return [Case(c.key, c.files, c.positive, tuple(matches[c.key]["levels"]),
                 matches[c.key]["shift"], match_id) for c in sources]


def volume_reference(v, levels=LEVELS):
    if v.shape != convert.SHAPE or not np.isfinite(v).all():
        raise ValueError("Invalid OASIS-2 volume")
    low, high = float(v.min()), float(v.max())
    if low == high:
        raise ValueError("Constant OASIS-2 volume")
    block = v[:, levels, :].transpose(1, 0, 2)
    return np.round((block - low) * (255.0 / (high - low))).astype(np.uint8)


def read(case):
    if len(case.files) == 1:
        return volume_reference(convert.load_raw(case.files[0]), case.levels)
    if len(case.files) != len(LEVELS):
        raise ValueError("Incomplete stack")
    images = []
    for path in case.files:
        with Image.open(path) as im:
            if im.size != (496, 248) or im.format != "JPEG":
                raise ValueError("Unexpected OASIS-1 JPEG format")
            images.append(np.array(im.convert("L")))
    return np.stack(images)


def _pixel_hashes(case):
    hashes = []
    for image in read(case):
        if not np.ptp(image):
            raise ValueError("Constant source image")
        hashes.append(hashlib.sha256(image.tobytes()).hexdigest())
    return hashes


def inventory(splits, dispatch=map):
    """Check decoded pixels across both OASIS-1 partitions before pilot selection."""
    seen, people, manifest = set(), set(), {}
    for stage, cases in splits.items():
        rows = []
        for case, hashes in zip(cases, dispatch(_pixel_hashes, cases), strict=True):
            if case.key in people:
                raise ValueError("Participant appears twice")
            people.add(case.key)
            for fingerprint in hashes:
                if fingerprint in seen:
                    raise ValueError("Repeated source pixels within or across scans")
                seen.add(fingerprint)
            if case.levels != matching.levels(case.shift):
                raise ValueError("Inconsistent matched slice indices")
            rows.append((case.key, case.positive, case.levels, case.matching_id, hashes))
        manifest[stage] = rows
    return manifest


def stacks(raw, names):
    if len(raw) != 9:
        raise ValueError("Expected nine slices")
    if tuple(names) == ("original",):
        return {"original": raw}
    images = {name: [] for name in names}
    for level, source in enumerate(raw, 1):
        try:
            versions = render(source, names)
        except InvalidMask as exc:
            raise InvalidMask(f"Stack position {level}: {exc}") from exc
        for name, image in versions.items():
            if not np.ptp(image):
                raise ValueError(f"Constant output at stack position {level} for {name}")
            images[name].append(image)
    return {k: np.stack(v) for k, v in images.items()}


def audit_fingerprint():
    """Bind the overlap evidence to raw scans, tables and all slices used by registration."""
    table = clinical.matching_fields()
    root = Path("data/oasis2/scans")
    visits = {p.parent.parent.name for p in root.glob("*/RAW/mpr-1.nifti.img")}
    if visits != set(table) or len({v[:9] for v in visits}) != 150:
        raise ValueError("Missing or unexpected longitudinal visits")
    files = [clinical.TABLE, oasis.ROOT / oasis.CLINICAL_CSV]
    for v in sorted(visits):
        img = root / v / "RAW/mpr-1.nifti.img"
        files.extend((img, img.with_suffix(".hdr")))
    paths = index(oasis.ROOT / oasis.IMAGES_DIR)
    for key in sorted(oasis.load_clinical(oasis.ROOT / oasis.CLINICAL_CSV)):
        if key in paths:
            files.extend(paths[key][k] for k in range(100, 161))
        else:
            img = Path("data/oasis1_raw/scans") / f"{key}_MR1_mpr-1_anon.img"
            files.extend((img, img.with_suffix(".hdr")))
    result = hashlib.sha256()
    for path in files:
        result.update(str(path).encode())
        with path.open("rb") as f:
            result.update(hashlib.file_digest(f, "sha256").digest())
    return result.hexdigest()


def audit(work):
    import json
    from dementia.nine import overlap, same

    directory = work / "private/overlap"
    if (directory / "verified.json").exists():
        verify_audit(work)
        return
    fingerprint = audit_fingerprint()
    directory.mkdir(parents=True, exist_ok=True)
    # Keep overlap evidence with this run, separate from other experiments.
    overlap.OUT = same.OUT = directory
    overlap.main()
    overlap.recheck()
    overlap.identical()
    followup_sources()
    evidence = {k: hashlib.sha256((directory / k).read_bytes()).hexdigest()
                for k in ("pairs.json", "pairs_recheck.json", "identical.json")}
    (directory / "verified.json").write_text(json.dumps(dict(inputs=fingerprint, files=evidence)))


def verify_audit(work):
    import json
    from dementia.nine import same

    directory = work / "private/overlap"
    stamp = json.loads((directory / "verified.json").read_text())
    if stamp["inputs"] != audit_fingerprint():
        raise ValueError("Overlap inputs changed")
    for name in ("pairs.json", "pairs_recheck.json", "identical.json"):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != stamp["files"][name]:
            raise ValueError("Overlap evidence changed")
    same.OUT = directory
