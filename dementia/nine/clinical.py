"""OASIS-2 clinical table (official spreadsheet) without extra dependencies."""
from __future__ import annotations

from dementia.longitudinal import TABLE, clinical_table as rows


def matching_fields() -> dict[str, dict]:
    """Per visit: sex, age, head volume. Deliberately leaves out group, CDR and MMSE."""
    return {r["MRI ID"]: {"person": r["Subject ID"], "sex": r["M/F"], "age": float(r["Age"]), "etiv": float(r["eTIV"])} for r in rows()}


def diagnoses() -> dict[str, dict]:
    """First-visit values used for eligibility and the binary reference."""
    return {
        row["MRI ID"]: {"cdr": float(row["CDR"]), "age": float(row["Age"])}
        for row in rows() if row["MRI ID"].endswith("_MR1")
    }
