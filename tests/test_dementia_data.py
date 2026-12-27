import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dementia import data


def _make_fake_oasis(root: Path) -> Path:
    """Create a tiny synthetic OASIS-1 directory for unit testing (invented IDs and values, NOT real data)."""
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "oasis_cross-sectional.csv"
    rows = [
        # Eligible: MR1, age >= 60, CDR 0.0 (Non-demented)
        ["OAS1_9001_MR1", "F", "R", "70", "3", "2", "30", "0", "1500", "0.750", "1.200", ""],
        # Ineligible: age < 60
        ["OAS1_9002_MR1", "F", "R", "50", "3", "2", "30", "0", "1500", "0.800", "1.200", ""],
        # Eligible: MR1, age >= 60, CDR 0.5 (Demented)
        ["OAS1_9003_MR1", "F", "R", "70", "3", "2", "25", "0.5", "1500", "0.700", "1.200", ""],
        # Repeat session MR2: must be excluded to keep 1 scan per participant
        ["OAS1_9001_MR2", "F", "R", "70", "3", "2", "30", "0", "1500", "0.750", "1.200", "1"],
        # Eligible in CSV, but missing images on disk
        ["OAS1_9099_MR1", "M", "R", "80", "3", "2", "24", "1", "1500", "0.690", "1.170", ""],
        # Eligible: MR1, age >= 60, CDR 1.0 (Demented)
        ["OAS1_9010_MR1", "M", "R", "78", "2", "3", "22", "1", "1400", "0.700", "1.250", ""],
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "M/F", "Hand", "Age", "Educ", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF", "Delay"])
        w.writerows(rows)

    def write_jpg(path: Path, val: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((32, 32), val, dtype=np.uint8)).save(path, format="JPEG")

    img_root = root / "images" / "Data"
    # OAS1_9001: mpr-1 (keep) and mpr-2 (must be ignored by scan='mpr-1') + MR2 (must be ignored)
    for s in (120, 130, 140):
        write_jpg(img_root / "Non Demented" / f"OAS1_9001_MR1_mpr-1_{s}.jpg", 100)
        write_jpg(img_root / "Non Demented" / f"OAS1_9001_MR1_mpr-2_{s}.jpg", 200)
        write_jpg(img_root / "Non Demented" / f"OAS1_9001_MR2_mpr-1_{s}.jpg", 220)
    # OAS1_9002 (age 50): present on disk, must be excluded by min_age=60
    for s in (120, 130, 140):
        write_jpg(img_root / "Non Demented" / f"OAS1_9002_MR1_mpr-1_{s}.jpg", 110)
    # OAS1_9003 (CDR 0.5): matching Kaggle folder
    for s in (120, 130, 140):
        write_jpg(img_root / "Very mild Dementia" / f"OAS1_9003_MR1_mpr-1_{s}.jpg", 130)
    # OAS1_9010 (CDR 1.0): the label comes from the clinical table, never from the folder name
    for s in (120, 130, 140):
        write_jpg(img_root / "Non Demented" / f"OAS1_9010_MR1_mpr-1_{s}.jpg", 140)
    return root


def test_parse_slice_filename_extracts_metadata():
    parsed = data.parse_slice_filename(Path("Data/Very mild Dementia/OAS1_9003_MR1_mpr-1_125.jpg"))
    assert parsed == {
        "subject_id": "OAS1_9003",
        "session_id": "OAS1_9003_MR1",
        "session": "MR1",
        "scan": "mpr-1",
        "slice_idx": 125,
        "folder": "Very mild Dementia",
    }
    assert data.parse_slice_filename(Path("README.txt")) is None


def test_load_clinical_filters_mr1_and_min_age(tmp_path):
    root = _make_fake_oasis(tmp_path)
    records = data.load_clinical(root / "oasis_cross-sectional.csv", min_age=60)
    assert sorted(records) == ["OAS1_9001", "OAS1_9003", "OAS1_9010", "OAS1_9099"]
    assert records["OAS1_9001"].demented is False and records["OAS1_9001"].cdr == 0.0
    assert records["OAS1_9003"].demented is True and records["OAS1_9003"].cdr == 0.5


def test_load_participants_returns_float32_rgb_slices_for_single_scan(tmp_path):
    root = _make_fake_oasis(tmp_path)
    participants = data.load_participants(root, slice_indices=(120, 140))
    assert [p.id for p in participants] == ["OAS1_9001", "OAS1_9003", "OAS1_9010"]
    p0 = participants[0]
    assert sorted(p0.slices) == [120, 140]
    img = p0.slices[120]
    assert img.shape == (32, 32, 3) and img.dtype == np.float32
    assert 0.0 <= img.min() and img.max() <= 1.0
    # Verify mpr-1 (val ~100/255) was loaded, not mpr-2 (200) or MR2 (220)
    assert abs(float(img.mean()) - 100 / 255) < 0.03


def test_split_uses_people_with_images_only_and_never_overlaps(tmp_path):
    ids = data.split_ids(_make_fake_oasis(tmp_path))
    assert sorted(ids["dev"] + ids["test"]) == ["OAS1_9001", "OAS1_9003", "OAS1_9010"]


@pytest.mark.slow
@pytest.mark.skipif(not (data.ROOT / data.CLINICAL_CSV).exists(), reason="OASIS-1 is not downloaded")
def test_real_oasis_cohort_matches_the_proposal():
    clinical, ids = data.load_clinical(data.ROOT / data.CLINICAL_CSV), data.split_ids()
    assert {k: (len(v), sum(clinical[i].demented for i in v)) for k, v in ids.items()} == {"dev": (66, 32), "test": (100, 49)}
