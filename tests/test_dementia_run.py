import numpy as np
import pytest

from dementia import conditions, data
from medvlm import vlm
from scripts.run_dementia import aggregate_majority, aggregate_rows, run_slices, write_summary


def test_question_and_labels_match_proposal():
    assert conditions.QUESTION == "Does this brain MRI show signs of dementia? Answer only: Demented or Non-demented"
    assert conditions.LABELS == {"Demented": True, "Non-demented": False}
    assert "original" in conditions.CONDITIONS


def test_cdr_stratified_split_is_deterministic_disjoint_and_preserves_cdr_strata():
    # Synthetic cohort matching exact OASIS-1 CDR counts: 85, 58, 21, 2
    records = {}
    i = 0
    for cdr, count in ((0.0, 85), (0.5, 58), (1.0, 21), (2.0, 2)):
        for _ in range(count):
            sid = f"OAS1_{i:04d}"
            records[sid] = data.ClinicalRecord(
                subject_id=sid, session_id=f"{sid}_MR1", sex="F", age=75, mmse=28.0, cdr=cdr, demented=cdr >= 0.5
            )
            i += 1
    dev, test = data.stratified_participant_split(records, dev_frac=0.4, seed=42)
    assert set(dev).isdisjoint(test)
    assert set(dev) | set(test) == set(records)
    assert len(dev) == 66 and len(test) == 100
    # Verify every CDR stratum is preserved cleanly (especially rare CDR=2.0 -> 1 dev, 1 test)
    dev_cdrs = [records[s].cdr for s in dev]
    test_cdrs = [records[s].cdr for s in test]
    assert dev_cdrs.count(0.0) == 34 and test_cdrs.count(0.0) == 51
    assert dev_cdrs.count(0.5) == 23 and test_cdrs.count(0.5) == 35
    assert dev_cdrs.count(1.0) == 8 and test_cdrs.count(1.0) == 13
    assert dev_cdrs.count(2.0) == 1 and test_cdrs.count(2.0) == 1
    # Deterministic
    assert data.stratified_participant_split(records, dev_frac=0.4, seed=42) == (dev, test)


@pytest.mark.parametrize(
    "preds,expected",
    [
        ([True, True, False], True),
        ([False, False, True], False),
        ([True, True, None], True),
        ([False, False, None], False),
        ([True, False, None], None),  # tie -> conservative None (unparsed = wrong)
        ([None, None, None], None),
    ],
)
def test_aggregate_majority_rules(preds, expected):
    assert aggregate_majority(preds) is expected


def test_run_dementia_end_to_end_with_fake_model(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setitem(vlm.BACKENDS, "fake", lambda png, prompt, model: "Demented" if len(png) % 2 else "Non-demented")
    rng = np.random.default_rng(0)
    participants = [
        data.Participant(
            id=f"OAS1_{i:04d}",
            slices={s: np.repeat(rng.random((32, 48, 1)).astype(np.float32), 3, axis=-1) for s in (125, 138, 148)},
            demented=i % 2 == 0,
            cdr=0.5 if i % 2 == 0 else 0.0,
            age=75,
            sex="F",
            mmse=27.0,
        )
        for i in range(4)
    ]
    slice_rows = run_slices(participants, ["m"], ["original"], backend="fake", example_dir=tmp_path)
    assert len(slice_rows) == 4 * 3
    part_rows = aggregate_rows(slice_rows)
    assert len(part_rows) == 4
    write_summary(part_rows, tmp_path, "Dementia test", (125, 138, 148))
    text = (tmp_path / "summary.md").read_text()
    assert "| model | condition |" in text and "balanced_accuracy" in text and (tmp_path / "balanced_accuracy.png").exists()
