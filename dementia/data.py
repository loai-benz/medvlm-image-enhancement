"""OASIS-1 brain MRI: clinical table, 2D slices, and the split into 66 people to choose techniques and 100 to test.

Sources: the official clinical table (Washington University in St. Louis) and the public release of 2D axial JPG slices
on Kaggle (ninadaithal/imagesoasis). scripts/download_oasis.sh gets both.

Who is included: people aged 60 or older with a Clinical Dementia Rating (CDR), one scan each (first session, mpr-1).
Label: CDR 0 = non-demented, CDR 0.5 or more = demented.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("data/oasis")
CLINICAL_CSV = "oasis_cross-sectional.csv"
IMAGES_DIR = "images"
DEFAULT_SLICES = (125, 138, 148)  # first test: medial temporal, lower ventricular, upper ventricular level
SPLIT_SEED = 42
DEV_FRAC = 0.40

_SLICE_RE = re.compile(
    r"^(?P<subject_id>OAS1_\d{4})_(?P<session>MR\d+)_(?P<scan>mpr-\d+)_(?P<slice_idx>\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClinicalRecord:
    subject_id: str  # e.g. "OAS1_0001"
    session_id: str  # e.g. "OAS1_0001_MR1"
    sex: str  # "M" or "F"
    age: int
    mmse: float | None
    cdr: float
    demented: bool  # True if CDR >= 0.5 else False
    etiv: float | None = None
    nwbv: float | None = None


@dataclass
class Participant:
    id: str  # subject_id, e.g. "OAS1_0001"
    slices: dict[int, np.ndarray]  # slice_idx -> float32 (H, W, 3) in [0, 1]
    demented: bool  # ground truth from official WashU CDR >= 0.5
    cdr: float
    age: int
    sex: str
    mmse: float | None = None


def _opt_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip()
    return float(s) if s else None


def parse_slice_filename(path: Path) -> dict | None:
    """Parse `OAS1_XXXX_MR1_mpr-1_YYYY.jpg` into structured metadata, or None if not an OASIS slice."""
    m = _SLICE_RE.match(path.name)
    if not m:
        return None
    subject_id = m.group("subject_id").upper()
    session = m.group("session").upper()
    return {
        "subject_id": subject_id,
        "session_id": f"{subject_id}_{session}",
        "session": session,
        "scan": m.group("scan").lower(),
        "slice_idx": int(m.group("slice_idx")),
        "folder": path.parent.name,
    }


def load_clinical(
    csv_path: Path | str,
    min_age: int = 60,
    session: str = "MR1",
) -> dict[str, ClinicalRecord]:
    """Load official WashU OASIS-1 clinical records filtered by session, minimum age, and non-null CDR."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"OASIS-1 clinical CSV not found at {path} - run scripts/download_oasis.sh")
    records: dict[str, ClinicalRecord] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            session_id = (row.get("ID") or "").strip()
            if not session_id or not session_id.upper().endswith(f"_{session.upper()}"):
                continue
            age_val = _opt_float(row.get("Age"))
            cdr_val = _opt_float(row.get("CDR"))
            if age_val is None or cdr_val is None or age_val < min_age:
                continue
            subject_id = session_id.rsplit("_", 1)[0].upper()
            if subject_id in records:
                raise ValueError(f"duplicate clinical record for {subject_id} ({session})")
            records[subject_id] = ClinicalRecord(
                subject_id=subject_id,
                session_id=session_id.upper(),
                sex=(row.get("M/F") or "").strip().upper(),
                age=int(round(age_val)),
                mmse=_opt_float(row.get("MMSE")),
                cdr=cdr_val,
                demented=cdr_val >= 0.5,
                etiv=_opt_float(row.get("eTIV")),
                nwbv=_opt_float(row.get("nWBV")),
            )
    return records


def index_slices(image_root: Path | str, scan: str = "mpr-1", session: str = "MR1") -> dict[str, dict[int, Path]]:
    """person -> slice number -> file, for one scan per person."""
    root = Path(image_root)
    if not root.exists():
        raise FileNotFoundError(f"OASIS-1 image directory not found at {root} - run scripts/download_oasis.sh")
    indexed: dict[str, dict[int, Path]] = {}
    for path in sorted(root.rglob("*")):
        meta = parse_slice_filename(path)
        if meta and meta["session"] == session and meta["scan"] == scan:
            indexed.setdefault(meta["subject_id"], {})[meta["slice_idx"]] = path
    return indexed


def load_participants(
    root: Path | str = ROOT,
    slice_indices: tuple[int, ...] | list[int] = (),
    subject_ids: list[str] | None = None,
    min_age: int = 60,
    scan: str = "mpr-1",
    session: str = "MR1",
) -> list[Participant]:
    """Load eligible OASIS-1 participants with the explicitly requested axial `slice_indices`."""
    if not slice_indices:
        raise ValueError("slice_indices must be non-empty; choose axial slice indices explicitly")
    base = Path(root)
    clinical = load_clinical(base / CLINICAL_CSV, min_age=min_age, session=session)
    indexed = index_slices(base / IMAGES_DIR, scan=scan, session=session)

    eligible = sorted(set(clinical) & set(indexed))
    if subject_ids is not None:
        missing = sorted(set(subject_ids) - set(eligible))
        if missing:
            raise KeyError(f"requested subject_ids not in eligible OASIS-1 cohort: {missing[:5]}")
        selected = sorted(subject_ids)
    else:
        selected = eligible

    participants: list[Participant] = []
    for sid in selected:
        rec = clinical[sid]
        avail = indexed[sid]
        slices: dict[int, np.ndarray] = {}
        for idx in slice_indices:
            if idx not in avail:
                raise KeyError(f"slice {idx} missing for {sid} ({session}, {scan})")
            with Image.open(avail[idx]) as im:
                g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            slices[idx] = np.repeat(g[..., None], 3, axis=-1)
        participants.append(
            Participant(
                id=sid,
                slices=slices,
                demented=rec.demented,
                cdr=rec.cdr,
                age=rec.age,
                sex=rec.sex,
                mmse=rec.mmse,
            )
        )
    return participants


def stratified_participant_split(
    records: dict[str, ClinicalRecord],
    dev_frac: float = DEV_FRAC,
    seed: int = SPLIT_SEED,
) -> tuple[list[str], list[str]]:
    """Deterministic participant-level dev/test split stratified by CDR severity (zero slice leakage)."""
    rng = np.random.default_rng(seed)
    by_cdr: dict[float, list[str]] = {}
    for sid, rec in sorted(records.items()):
        by_cdr.setdefault(rec.cdr, []).append(sid)
    dev, test = [], []
    for cdr in sorted(by_cdr):
        group = by_cdr[cdr]
        perm = [group[i] for i in rng.permutation(len(group))]
        k = round(len(group) * dev_frac)
        if len(group) >= 2:
            k = max(1, min(len(group) - 1, k))
        dev.extend(perm[:k])
        test.extend(perm[k:])
    return sorted(dev), sorted(test)


def split_ids(root: Path | str = ROOT) -> dict[str, list[str]]:
    """{"dev": 66 people, "test": 100 people}, the same in every run."""
    base = Path(root)
    clinical, indexed = load_clinical(base / CLINICAL_CSV), index_slices(base / IMAGES_DIR)
    dev, test = stratified_participant_split({s: clinical[s] for s in sorted(set(clinical) & set(indexed))})
    return {"dev": dev, "test": test}
