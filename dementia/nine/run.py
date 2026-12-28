"""Run one stage at a time on the Colab VM. See docs/mri-nine.md."""
import argparse
import csv
import math
import re
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from dementia.nine import cpu

if __name__ == "__main__":
    cpu.limit_threads()

import numpy as np
import PIL
from PIL import Image

from dementia.nine import data, ollama as client, report
from dementia.nine.conditions import CONDITIONS, FAMILIES
from dementia.nine.cache import prepared, verified

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("core", "dementia", "dementia/nine", "medvlm")


def code_hash():
    files = [p for pkg in PACKAGES for p in (ROOT / pkg).glob("*.py")]
    files += [ROOT / name for name in ("uv.lock", "pyproject.toml", "scripts/download_oasis.sh",
                                      "scripts/mri_download.py", "scripts/oasis_followup.json")]
    return client.digest({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def save(path, obj):
    """Immutable, atomic records. Checkpoint files are separate from aggregate exports."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = obj if isinstance(obj, str) else json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"{path.name} differs from the locked run. Use a fresh work directory.")
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def read_record(path):
    if not path.is_file():
        raise ValueError(f"Missing prerequisite {path.name}")
    return json.loads(path.read_text())


def checkpoint(path, run_id, images, context, scores=None, key=None, tokens=None):
    body = client.request(images)
    fingerprint = client.digest([run_id, body])
    if path.exists():
        record = read_record(path)
        if (record["input"] != fingerprint or record["run"] != run_id
                or client.digest(record["reply"]) != record["checksum"]):
            raise ValueError("Checkpoint does not match input, protocol or reply")
    else:
        reply = client.generate(body, context)
        record = dict(run=run_id, input=fingerprint, reply=reply, checksum=client.digest(reply))
        save(path, record)
    if scores is not None:
        scores[key] = client.margin(record["reply"], tokens)
    return client.parse(record["reply"]["answer"])


def previews(cases, target, masks=False, dispatch=map, run_id=None):
    """Private, label-blind contact sheets. Three participants per numbered page."""
    target.parent.mkdir(parents=True, exist_ok=True)
    pages = target.with_suffix("")
    pages.mkdir(exist_ok=True)
    if masks:
        files = prepared(cases, ("brain_window", "brain_only", "A_prepared"),
                         target.parent / "prepared" / "check", run_id or code_hash(), dispatch)
    for start in range(0, len(cases), 3):
        rows = []
        for i, case in enumerate(cases[start:start+3], start+1):
            raw = data.read(case)
            rows.append(np.hstack(raw))
            if masks:
                with verified(files[i-1]) as check:
                    rows.append(np.hstack(check["brain_only"]))
                    rows.append(np.hstack([np.asarray(Image.fromarray(x).resize(
                        (raw.shape[2], raw.shape[2]))) for x in check["A_prepared"]]))
        page = Image.fromarray(np.vstack(rows))
        page.save(pages / f"{start//3+1:03}.png")
        if not start:
            page.save(target)
    match = data.matching
    return dict(people=len(cases), slices=len(cases)*9, mask_checks=masks,
                fixed_covered=sum(match.covered(data.LEVELS, c.shift) for c in cases),
                matched_covered=sum(match.covered(c.levels, c.shift) for c in cases),
                boundary_adjusted=sum(c.levels[0] != data.LEVELS[0]-c.shift for c in cases))


def link(work, stage, run_id):
    marker = read_record(work / f"{stage}.complete.json")
    content = (work / "aggregate" / f"{stage}.csv").read_text()
    if marker["run"] != run_id or marker["table"] != client.digest(content):
        raise ValueError("Invalid previous stage or changed results")
    selection = marker["selection"]
    if stage in ("dev", "internal"):
        if not selection:
            raise ValueError("Descriptive results have no shortlist")
        frozen = read_record(work / "aggregate" / f"{stage}_selection.json")
        if frozen != selection or len(selection["names"]) != (5 if stage == "dev" else 2):
            raise ValueError("Shortlist changed after selection")
    return selection.get("names", [])


def score_stage(work, stage, cases, names, run_id, context, tokens=None, metric="ba", workers=1):
    # Split original and interventions so the original never invokes segmentation.
    records = work / "private" / ("dev" if stage == "baseline" else stage)
    truth = {case.key: case.positive for case in cases}
    if len(truth) != len(cases) or len(set(names)) != len(names):
        raise ValueError("Duplicate participant or condition")
    predictions = {k: {} for k in ("original", *names)}
    scores = {k: {} for k in predictions} if tokens else None
    if names:
        with cpu.pool(workers) as dispatch:
            files = prepared(cases, names, work / "private" / "prepared" / stage, run_id, dispatch)
    for i, case in enumerate(cases):
        path = records / str(i) / "original.json"
        if stage == "dev" and not path.exists():
            raise ValueError("Missing locked development baseline response")
        predictions["original"][case.key] = checkpoint(path, run_id, data.read(case), context,
                                                       scores["original"] if tokens else None, case.key, tokens)
        print(f"{stage} original {i+1}/{len(cases)}", flush=True)

    if names:
        score_variants(cases, names, records, run_id, context, predictions, scores, tokens, files)
    rows, secondary = report.summarize(truth, predictions, scores=scores)
    public = work / "aggregate"
    table = report.table(rows)
    save(public / f"{stage}.csv", table)
    descriptive = stage == "dev" and metric is None
    selection = {} if descriptive else report.shortlist(stage, rows, metric)
    if descriptive:
        save(public / "dev_status.json", dict(descriptive_only=True, selected=[], next_stage=None))
        print("Development results are descriptive only. No shortlist or later stage.")
    if stage == "baseline":
        decision = baseline_gate(rows[0], bool(tokens))
        save(public / "baseline_gate.json", decision)
        print(json.dumps(decision, indent=2))
    if secondary:
        save(public / f"{stage}_components.csv", report.table(secondary))
    if names:
        report.plot(rows, public / f"{stage}.png")
    print(json.dumps(rows[0], indent=2))
    if selection:
        save(public / f"{stage}_selection.json", selection)
    save(work / f"{stage}.complete.json", dict(run=run_id, table=client.digest(table), selection=selection))


def score_variants(cases, names, records, run_id, context, predictions, scores, tokens, files):
    for i, case in enumerate(cases):
        with verified(files[i]) as archive:
            for name in names:
                path = records / str(i) / f"{name}.json"
                predictions[name][case.key] = checkpoint(path, run_id, archive[name], context,
                                                        scores[name] if scores else None, case.key, tokens)
            if i == 0:
                centers = {"original": data.read(case)[4], **{k: archive[k][4] for k in names}}
                labels = {k: v[case.key] for k, v in predictions.items()}
                report.examples(centers, labels, case.positive, records / "examples.png")
        print(f"Scored variants {i+1}/{len(cases)}", flush=True)


def baseline_gate(row, continuous):
    """Prespecified screening safeguards, independent of enhancement outcomes."""
    if row["n"] != 66:
        raise ValueError("Expected 66 original stacks")
    metric = "auroc" if min(row["predicted_negative"], row["predicted_positive"]) < 5 else "ba"
    available = continuous and row["score_n"] == 66 and "auroc_low" in row
    ba_pass = row["ba_low"] > .5
    auc_pass = available and row["auroc_low"] > .5
    if row["unparsed_positive"] + row["unparsed_negative"] > .10 * row["n"]:
        status = "pause_readability"
    elif not (ba_pass or auc_pass):
        status = "descriptive_only"
    elif metric == "auroc" and not available:
        status = "pause_missing_selection_metric"
    else:
        status = "proceed"
    return dict(status=status, metric=metric, ba_pass=ba_pass, auroc_pass=auc_pass,
                auroc_available=available)


def locked_metric(work, run_id, continuous, stage="internal"):
    link(work, "baseline", run_id)
    path = work / "aggregate/baseline.csv"
    rows = list(csv.DictReader(path.read_text().splitlines()))
    if len(rows) != 1 or rows[0]["condition"] != "original":
        raise ValueError("Invalid baseline table")
    fields = ["n", "unparsed_negative", "unparsed_positive", "predicted_negative", "predicted_positive",
              "ba_low", "score_n", "auroc_low"]
    row = {k: float(rows[0][k]) for k in fields if rows[0].get(k)}
    gate = baseline_gate(row, continuous)
    if read_record(work / "aggregate/baseline_gate.json") != gate:
        raise ValueError("Baseline gate changed")
    if stage == "dev" and gate["status"] in ("descriptive_only", "pause_missing_selection_metric"):
        return None
    if gate["status"] != "proceed":
        raise ValueError(f"Screen blocked by baseline decision: {gate['status']}")
    return gate["metric"]


def marker_reply(attempt, name, body, context):
    """Keep each synthetic response even when a later position fails."""
    path = attempt / f"{name}.json"
    try:
        reply = client.generate(body, context)
    except client.IncompleteGeneration as error:
        save(path, error.evidence)
        raise
    save(path, reply)
    return reply


def technical_stage(stage, work, cases, identity, layout, pilot_id):
    marker = stage == "marker"
    count = {"marker": 9, "pilot": 12, "repeat": 3}[stage]
    if not marker and (len(cases) < count or len({c.key for c in cases[:count]}) != count):
        raise ValueError("Need distinct pilot participants")
    if marker:
        if (work / "marker_trial.json").exists():
            raise ValueError("Marker trial already recorded. Review the existing evidence.")
        # Claim the trial before the first request, including a failed negative control.
        attempt = work / "private/marker_attempt"
        try:
            attempt.mkdir(parents=True, exist_ok=False, mode=0o700)
        except FileExistsError as exc:
            raise ValueError("Marker attempt already recorded. Inspect the private evidence.") from exc
        save(attempt / "protocol.json", {"run": pilot_id})
        controls = [marker_reply(attempt, name, client.marker_control(mark), layout["context"])
                    for name, mark in (("square", True), ("empty", False))]
        save(work / "private" / f"controls-{client.digest(controls)[:16]}.json", controls)
        if [r["answer"].strip().rstrip(".").lower() for r in controls] != ["yes", "no"]:
            raise ValueError("Single-image marker controls failed. Investigate question and delivery.")
    else:
        tokens, probes = client.label_probes(layout["context"])
        save(work / "private" / f"probes-{stage}-{client.digest(probes)[:16]}.json", probes)
    trial = []
    for i in range(count):
        body = client.marker_request(i+1) if marker else client.request(data.read(cases[i]))
        check = client.verify_layout(body, identity)
        if check["context"] != layout["context"] or (not marker and check != layout):
            raise ValueError("Inconsistent rendered placement")
        if marker:
            trial.append(marker_reply(attempt, f"position-{i+1}", body, layout["context"]))
        else:
            trial.append(client.generate(body, layout["context"]))
    save(work / "private" / f"{stage}-{client.digest(trial)[:16]}.json", trial)
    if marker:
        passed = [bool(re.fullmatch(rf"(?:slice\s*)?{i}[.]?", r["answer"].strip(), re.I))
                  for i, r in enumerate(trial, 1)]
        print("Marker positions correct", sum(passed), "of 9")
        evidence = dict(run=pilot_id, passed=passed, single_image_controls=True,
                        trial=client.digest(trial), controls=client.digest(controls))
        save(work / "marker_trial.json", evidence)
        if not all(passed):
            raise ValueError("Marker localization failed. Review the recorded evidence before proceeding.")
        save(work / "marker.json", evidence)
        return
    labels = [client.parse(r["answer"]) for r in trial]
    margins = [client.margin(r, tokens) for r in trial]
    summary = dict(run=pilot_id, labels=labels, margins=margins, tokens=tokens)
    print("Parsed", count-labels.count(None), "of", count, "with both label starts", count-margins.count(None))
    print("Seconds per request", [round(r["seconds"], 2) for r in trial])
    if stage == "pilot" and labels.count(None) > 1:
        raise ValueError("More than one unreadable pilot response")
    if stage == "repeat":
        pilot = read_record(work / "pilot.json")
        if labels != pilot["labels"][:3]:
            raise ValueError("Pilot answers changed across runs")
        summary["stable_scores"] = tokens == pilot["tokens"] and all(a is not None and b is not None and math.isclose(a,b,abs_tol=1e-5)
                                       for a,b in zip(margins, pilot["margins"][:3]))
    save(work / f"{stage}.json", summary)


def review_marker(work, pilot_id, note):
    """Allow a documented single positional miss after successful delivery checks."""
    trial = read_record(work / "marker_trial.json")
    if trial["run"] != pilot_id or not trial["single_image_controls"] or len(trial["passed"]) != 9:
        raise ValueError("Invalid marker review evidence")
    if sum(trial["passed"]) != 8:
        raise ValueError("Review can only accept one missed position")
    for key, prefix in (("trial", "marker"), ("controls", "controls")):
        replies = read_record(work / "private" / f"{prefix}-{trial[key][:16]}.json")
        if client.digest(replies) != trial[key]:
            raise ValueError("Marker evidence changed")
    if not note or not note.strip():
        raise ValueError("Document the delivery and marker review with --review-note")
    save(work / "marker.json", {**trial, "review_note": note.strip()})


def require_internal(work):
    protocol = read_record(work / "protocol.json")
    run_id = client.digest(protocol)
    locked_metric(work, run_id, protocol["continuous"], "followup")
    link(work, "internal", run_id)


def run(stage, work, review_note=None, workers=1):
    if stage in ("audit", "check-followup", "followup"):
        require_internal(work)
    if stage == "audit":
        data.audit(work)
        return
    with cpu.pool(workers) as dispatch:
        splits = data.oasis1(work, dispatch=dispatch)
        inputs = client.digest(data.inventory(splits, dispatch))
        config = dict(source=code_hash(), template_levels=data.LEVELS, slice_selection="dev_matched", python=sys.version.split()[0],
                      numpy=np.__version__, pillow=PIL.__version__, families=FAMILIES, inputs=inputs)
        save(work / "inventory.json", config)
        cases = splits["dev"]
        if stage == "check":
            checks = previews(cases, work / "private/dev_preview.png", masks=True, dispatch=dispatch, run_id=client.digest(config))
            save(work / "aggregate/dev_checks.json", checks)
            save(work / "check.complete.json", dict(inputs=inputs, checks=checks))
            print("OASIS-1 inventory verified. Inspect the private development preview.")
            return

        followup = stage in ("check-followup", "followup")
        if followup:
            data.verify_audit(work)
            splits["followup"] = data.oasis2(work, dispatch=dispatch)
            extra = client.digest(data.inventory({"followup": splits["followup"]}, dispatch))
            save(work / "followup_inputs.json", {"inputs": extra})
            if stage == "check-followup":
                checks = previews(splits["followup"], work / "private/followup_preview.png")
                save(work / "aggregate/followup_checks.json", checks)
                save(work / "check-followup.complete.json", dict(inputs=extra, checks=checks))
                print("Inspect native orientation, order and physical scale before follow-up.")
                return

    if (not (work / "private/dev_preview.png").exists()
            or read_record(work / "check.complete.json")["inputs"] != inputs):
        raise ValueError("Run check first")
    identity = client.identity()
    # Check the tagged question with synthetic pixels before submitting a participant.
    layout = client.verify_layout(client.request(np.zeros((9, 248, 496), dtype=np.uint8)), identity)
    setup = dict(**config, runtime=identity, layout=layout)
    save(work / "pilot_protocol.json", setup)
    pilot_id = client.digest(setup)
    if stage == "review-marker":
        review_marker(work, pilot_id, review_note)
        return
    for check in ("marker", "pilot", "repeat"):
        if stage == check:
            technical_stage(stage, work, cases, identity, layout, pilot_id)
            return
        if read_record(work / f"{check}.json")["run"] != pilot_id:
            raise ValueError("Pilot protocol mismatch")
    marker = read_record(work / "marker.json")
    pilot = read_record(work / "pilot.json")
    repeated = read_record(work / "repeat.json")
    continuous = (None not in pilot["margins"] and len(set(pilot["margins"])) > 1
                  and repeated["stable_scores"])
    tokens = pilot["tokens"] if continuous else None
    protocol = dict(**setup, continuous=continuous, label_tokens=tokens,
                    marker_correct=sum(marker["passed"]), marker_reviewed="review_note" in marker,
                    checks=client.digest([marker, pilot, repeated]))
    if stage == "freeze":
        save(work / "freeze.json", dict(protocol=client.digest(protocol)))
    if read_record(work / "freeze.json")["protocol"] != client.digest(protocol):
        raise ValueError("Frozen pilot changed")
    save(work / "protocol.json", protocol)
    run_id = client.digest(protocol)
    context = layout["context"]
    save(work / "aggregate/protocol.json", {k: v for k, v in protocol.items()
         if k not in ("inputs", "layout", "checks")} | {"context": context, "images": layout["image_count"]})
    if stage == "freeze":
        print("Frozen protocol. Continuous ranking enabled:", continuous)
        return
    metric = "ba" if stage == "baseline" else locked_metric(work, run_id, continuous, stage)
    if stage == "baseline":
        names = []
    elif stage == "dev":
        names = [key for key in CONDITIONS if key != "original"]
    elif stage == "internal":
        names = link(work, "dev", run_id)
        cases = splits["internal"]
    else:
        if (not (work / "private/followup_preview.png").is_file()
                or read_record(work / "check-followup.complete.json")["inputs"] != extra):
            raise ValueError("Run check-followup first")
        names = link(work, "internal", run_id)
        cases = splits["followup"]
        run_id = client.digest([run_id, extra])
    score_stage(work, stage, cases, names, run_id, context, tokens, metric, workers)


def choose_workers(work, requested=None):
    cpus, available = cpu.resources()
    allowed = cpu.candidates(cpus, available)
    if requested is not None:
        if requested not in allowed:
            raise ValueError(f"Worker count exceeds current resource limits. Choose from {allowed}.")
        return requested
    path = work / "private/cpu_benchmark.json"
    if path.exists():
        result = read_record(path)
        if result["source"] == code_hash() and result["cpus"] == cpus:
            candidates = [n for n in allowed if str(n) in result["seconds"]]
            if candidates:
                return min(candidates, key=lambda n: result["seconds"][str(n)])
    return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["benchmark", "check", "marker", "review-marker", "pilot", "repeat", "freeze", "baseline", "dev", "internal",
                                     "audit", "check-followup", "followup"])
    p.add_argument("--work", type=Path, required=True, help="private persistent checkpoint directory")
    p.add_argument("--review-note", help="private justification after reviewing a single marker miss")
    p.add_argument("--workers", type=int, choices=(1, 2, 4, 6),
                   help="CPU worker override. Default uses the matching benchmark or one process.")
    args = p.parse_args()
    if args.review_note and args.stage != "review-marker":
        p.error("--review-note only applies to review-marker")
    os.umask(0o077)
    if args.stage == "benchmark":
        if args.workers is not None:
            p.error("benchmark measures all supported worker counts automatically")
        from dementia.nine.benchmark import benchmark
        benchmark(args.work, code_hash())
        return
    workers = choose_workers(args.work, args.workers)
    print("Preprocessing workers:", workers, flush=True)
    run(args.stage, args.work, args.review_note, workers)


if __name__ == "__main__":
    main()
