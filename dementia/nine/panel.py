"""Transfer to two VLMs with one optional extension on the nine-slice MRI protocol. See docs/mri-nine.md."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from dementia.nine import run as nine, data, report, panel_backends
from dementia.nine.run import read_record, save
from dementia.nine.ollama import digest, request
from dementia import stats

COHORTS = {"internal": 100, "followup": 33}

def summarize(cases, results, reps=10000, optional=False):
    keys = [c.key for c in cases]
    y = np.array([c.positive for c in cases], dtype=bool)
    if len(set(keys)) != len(keys) or len(set(y)) != 2 or "original" not in results:
        raise ValueError("Need distinct participants, both classes and original")
    weights = stats.boot_weights(y, reps, seed=42)
    rows = []
    for name in dict.fromkeys(("original", *results)):
        if results[name].keys() != set(keys):
            raise ValueError("Participant mismatch")
        records = [results[name][key] for key in keys]
        values = np.array([r["score"] for r in records])
        if values.shape != y.shape or not np.all((0 <= values) & (values <= 1)):
            raise ValueError("Invalid MRI score")
        score = stats.auroc(y, values)
        draws = stats.boot_auroc(y, values, weights)
        lo, hi = stats.ci(draws)
        row = dict(condition=name,
                   n=len(y), positives=int(y.sum()), auroc=score, low95=lo, high95=hi,
                   constant=bool(np.ptp(values) == 0))
        if "letters" in records[0]:
            counts = [count for r in records for count in r["letters"]]
            row.update(no_letter=counts.count(0), one_letter=counts.count(1), orders=len(counts))
        if name == "original":
            baseline, original_draws = score, draws
        else:
            level = .95 if optional else 1 - .05 / (len(panel_backends.MODELS) * len(COHORTS))
            low, high = stats.ci(draws - original_draws, level=level)
            row.update(delta=score - baseline, delta_low=low, delta_high=high, delta_level=level)
        rows.append(row)
    return rows


def checkpoint(path, run_id, stack, predict):
    key = digest([run_id, stack.shape, str(stack.dtype), hashlib.sha256(stack.tobytes()).hexdigest()])
    if path.exists():
        record = read_record(path)
        if key != record["input"] or digest(record["result"]) != record["checksum"]:
            raise ValueError("Score checkpoint mismatch")
        return record["result"]
    result = predict(stack)
    if not 0 <= result["score"] <= 1:
        raise ValueError("Invalid score")
    save(path, dict(input=key, result=result, checksum=digest(result)))
    return result


def completed(folder, stage, run_id):
    marker = read_record(folder / f"{stage}.complete.json")
    table = (folder / "aggregate" / f"{stage}.csv").read_text()
    if run_id != marker["run"] or digest(table) != marker["table"]:
        raise ValueError("Previous stage or protocol changed")
    return list(csv.DictReader(table.splitlines()))


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(work, target):
    """After the primary follow-up, preserve just its original and first locked finalist."""
    anchor = read_record(work / "protocol.json")
    if anchor["source"] != nine.code_hash():
        raise ValueError("Use the original MedGemma bundle to create the handoff")
    main_id = digest(anchor)
    finalists = nine.link(work, "internal", main_id)
    selected = finalists[0]
    extra = read_record(work / "followup_inputs.json")["inputs"]
    followup_id = digest([main_id, extra])
    followup = completed(work, "followup", followup_id)
    internal = completed(work, "internal", main_id)
    if {r["condition"] for r in followup} != {"original", *finalists}:
        raise ValueError("Unexpected follow-up finalists")
    data.verify_audit(work)
    splits = data.oasis1(work)
    if digest(data.inventory(splits)) != anchor["inputs"]:
        raise ValueError("OASIS-1 cohort changed")
    cases = data.oasis2(work)
    if digest(data.inventory({"followup": cases})) != extra:
        raise ValueError("Follow-up cohort changed")
    for cohort, people, rows, source_id in (
            ("internal", splits["internal"], internal, main_id),
            ("followup", cases, followup, followup_id)):
        export_cohort(work, target / cohort, cohort, people, selected, rows, source_id)
    save(target / "handoff.json", {c: digest(read_record(target / c / "private_manifest.json"))
                                   for c in COHORTS})


def export_cohort(work, target, cohort, cases, selected, rows, source_id):
    by_name = {row["condition"]: row for row in rows}
    if (len(cases) != COHORTS[cohort] or len(by_name) != len(rows)
            or len(rows) != (6 if cohort == "internal" else 3)
            or not {"original", selected} <= by_name.keys()
            or any(int(row["n"]) != len(cases) for row in rows)):
        raise ValueError("Incomplete MedGemma cohort")
    arrays, labels = {}, []
    for i, case in enumerate(cases):
        labels.append(bool(case.positive))
        for name, stack in data.stacks(data.read(case), ["original", selected]).items():
            record = read_record(work / "private" / cohort / str(i) / f"{name}.json")
            if (record["run"] != source_id or record["input"] != digest([source_id, request(stack)])
                    or record["checksum"] != digest(record["reply"])):
                raise ValueError("Inputs differ from MedGemma")
            arrays[f"{i}_{name}"] = stack
    target.mkdir(parents=True, exist_ok=True)
    path = target / "private_inputs.npz"
    with tempfile.NamedTemporaryFile(dir=target, delete=False) as tmp:
        np.savez_compressed(tmp, **arrays)
    tmp = Path(tmp.name)
    if path.exists():
        if file_hash(tmp) != file_hash(path):
            tmp.unlink()
            raise ValueError("Existing transfer inputs differ")
        tmp.unlink()
    else:
        os.replace(tmp, path)
    manifest = dict(source_run=source_id, cohort=cohort, selected=selected, labels=labels, inputs=file_hash(path),
                    original=by_name["original"], enhanced=by_name[selected])
    save(target / "private_manifest.json", manifest)
    print("Private transfer set ready. Selected condition", selected)


def cohort_manifest(folder):
    record = read_record(folder / "private_manifest.json")
    if (record["cohort"] != folder.name or digest(record) != read_record(folder.parent / "handoff.json")[folder.name]):
        raise ValueError("Transfer manifest changed")
    return record


def transfer_inputs(folder):
    record = cohort_manifest(folder)
    path = folder / "private_inputs.npz"
    name = record["selected"]
    labels = record["labels"]
    if (name not in nine.CONDITIONS or name == "original" or len(labels) != COHORTS[folder.name]
            or not all(type(x) is bool for x in labels) or len(set(labels)) != 2
            or file_hash(path) != record["inputs"]):
        raise ValueError("Invalid transfer data")
    cases = [data.Case(str(i), (), label) for i, label in enumerate(labels)]
    with np.load(path, allow_pickle=False) as archive:
        expected = {f"{i}_{k}" for i in range(len(labels)) for k in ("original", name)}
        if set(archive.files) != expected:
            raise ValueError("Expected exactly one technique and original")
        stacks = {key: archive[key] for key in expected}
    if any(a.dtype != np.uint8 or a.ndim != 3 or len(a) != 9 for a in stacks.values()):
        raise ValueError("Invalid nine-slice input")
    return record, cases, stacks


def run(stage, folder, model):
    if model not in panel_backends.MODELS + panel_backends.OPTIONAL:
        raise ValueError("Unknown model")
    for cohort in COHORTS:
        run_cohort(stage, folder / cohort, model)


def run_cohort(stage, folder, model):
    record, cases, stacks = transfer_inputs(folder)
    lock = folder / model / "protocol.json"
    revision = read_record(lock)["backend"].get("revision") if lock.exists() else None
    backend, predict = panel_backends.load(model, revision)
    save(folder.parent / "transfer_gpu.json", {"gpu": backend["gpu"]})
    protocol = dict(model=model, backend=backend, transfer=digest(record), source=nine.code_hash())
    save(lock, protocol)
    run_id = digest(protocol)
    if stage in ("pilot", "repeat"):
        trials = [predict(stacks[f"{i}_original"]) for i in range(3)]
        if any(0 in r.get("letters", []) or not 0 <= r["score"] <= 1 for r in trials):
            raise ValueError("Pilot lacks usable scores")
        if stage == "repeat":
            pilot = read_record(folder / model / "pilot.json")
            if pilot["run"] != run_id or not np.allclose([r["score"] for r in pilot["trials"]],
                                                        [r["score"] for r in trials], rtol=0, atol=1e-6):
                raise ValueError("Pilot scores changed")
        save(folder / model / f"{stage}.json", dict(run=run_id, trials=trials))
        return
    if stage != "test":
        raise ValueError("Only the locked transfer test is permitted")
    for check in ("pilot", "repeat"):
        if read_record(folder / model / f"{check}.json")["run"] != run_id:
            raise ValueError("Pilot protocol mismatch")
    results = {"original": {}, record["selected"]: {}}
    for case in cases:
        for name in results:
            key = f"{case.key}_{name}"
            path = folder / model / "private" / f"{key}.json"
            results[name][case.key] = checkpoint(path, run_id, stacks[key], predict)
    content = report.table(summarize(cases, results, optional=model in panel_backends.OPTIONAL))
    save(folder / model / "aggregate/test.csv", content)
    save(folder / model / "test.complete.json", dict(run=run_id, table=digest(content)))


def comparison(folder, optional=False):
    for cohort in COHORTS:
        compare_cohort(folder / cohort, optional)


def compare_cohort(folder, optional):
    record = cohort_manifest(folder)
    original, enhanced = record["original"], record["enhanced"]
    rows = [dict(model="medgemma", metric="balanced accuracy", original=original["ba"],
                 enhanced=enhanced["ba"], delta=enhanced["delta_pp"], unit="percentage points",
                 coverage="95%", low=enhanced["low_pp"], high=enhanced["high_pp"])]
    if enhanced.get("auroc_delta"):
        rows.append(dict(model="medgemma", metric="first-token AUROC", original=original["auroc"],
                         enhanced=enhanced["auroc"], delta=enhanced["auroc_delta"], unit="AUROC",
                         coverage="95%", low=enhanced["auroc_delta_low"], high=enhanced["auroc_delta_high"]))
    for model in (panel_backends.OPTIONAL if optional else panel_backends.MODELS):
        lock = read_record(folder / model / "protocol.json")
        if lock["transfer"] != digest(record) or lock["model"] != model:
            raise ValueError("Incompatible transfer test")
        a, b = completed(folder / model, "test", digest(lock))
        if [a["condition"], b["condition"]] != ["original", record["selected"]]:
            raise ValueError("Inconsistent technique")
        rows.append(dict(model=model, metric="AUROC", original=a["auroc"], enhanced=b["auroc"],
                         delta=b["delta"], unit="AUROC", coverage=f'{float(b["delta_level"]):.2%}', low=b["delta_low"], high=b["delta_high"]))
    for row in rows:
        row.update(cohort=folder.name, n=COHORTS[folder.name], technique=record["selected"],
                   used_for_selection=folder.name == "internal")
    filename = "optional.csv" if optional else "transfer.csv"
    save(folder / "aggregate" / filename, report.table(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "compare", "compare-optional", *panel_backends.MODELS, *panel_backends.OPTIONAL])
    parser.add_argument("stage", nargs="?", choices=["pilot", "repeat", "test"])
    parser.add_argument("--transfer", type=Path, required=True, help="Private two-condition handoff")
    parser.add_argument("--work", type=Path, help="Primary MedGemma directory, export only")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "export" and args.work and not args.stage:
        export(args.work, args.transfer)
    elif args.action in ("compare", "compare-optional") and not args.stage and not args.work:
        comparison(args.transfer, optional=args.action == "compare-optional")
    elif args.action in panel_backends.MODELS + panel_backends.OPTIONAL and args.stage and not args.work:
        run(args.stage, args.transfer, args.action)
    else:
        parser.error("Use export --work DIR, MODEL STAGE or compare")
