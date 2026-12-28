"""Private, restartable preparation of one multi-condition file per participant."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from dementia.nine import data
from dementia.nine.ollama import digest


@contextmanager
def atomic_file(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            yield out
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def checksum(f):
    f.seek(0)
    value = hashlib.file_digest(f, "sha256").hexdigest()
    f.seek(0)
    return value


@contextmanager
def verified(entry):
    path, expected = entry
    with path.open("rb") as f:
        if checksum(f) != expected:
            raise ValueError("Prepared MRI file changed after preflight")
        with np.load(f, allow_pickle=False) as archive:
            yield archive


def prepare_case(job):
    index, case, names, folder, run_id = job
    raw = data.read(case)
    binding = digest([run_id, case.key, case.matching_id, case.levels, names, raw.shape,
                      raw.dtype.str, hashlib.sha256(raw.tobytes()).hexdigest()])
    path = folder / f"{index}.npz"
    stamp = path.with_suffix(".json")
    if stamp.is_file() and path.is_file():
        try:
            record = json.loads(stamp.read_text())
        except (ValueError, UnicodeError):
            record = None
        if isinstance(record, dict) and record.get("binding") == binding:
            with path.open("rb") as f:
                if checksum(f) == record.get("sha256"):
                    return (path, record["sha256"]), True
    try:
        versions = data.stacks(raw, names)
    except ValueError as exc:
        raise ValueError(f"Case {index + 1}, preparation failed: {exc}") from exc
    if set(versions) != set(names) or any(
            a.dtype != np.uint8 or a.ndim != 3 or len(a) != 9 for a in versions.values()):
        raise ValueError(f"Case {index + 1}, incomplete prepared stacks")
    with atomic_file(path) as f:
        np.savez(f, **versions)
        f.flush()
        fingerprint = checksum(f)
    # Only publish the manifest once the entire file is durable. A missing or
    # mismatched stamp after interruption causes just this case to be rebuilt.
    with atomic_file(stamp) as f:
        f.write(json.dumps(dict(binding=binding, sha256=fingerprint)).encode())
    return (path, fingerprint), False


def prepared(cases, names, folder, run_id, dispatch=map):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    jobs = ((i, case, tuple(names), folder, run_id) for i, case in enumerate(cases))
    entries = []
    hits = 0
    for entry, reused in dispatch(prepare_case, jobs):
        entries.append(entry)
        hits += reused
        print(f"Prepared {len(entries)}/{len(cases)} ({hits} cached)", flush=True)
    return entries
