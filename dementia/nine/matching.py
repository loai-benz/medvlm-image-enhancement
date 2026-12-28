"""Select source indices only. Registration images never enter a scored stack."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from dementia.nine import convert
from dementia import anatomy, prepare

TEMPLATE_LEVELS = tuple(prepare.nine_slices(0))
SOURCE = range(prepare.FIRST, prepare.LAST + 1)


def levels(shift):
    """Keep the whole block in range, without duplicating boundary slices."""
    return tuple(prepare.nine_slices(shift))


def covered(indices, shift, tolerance=4):
    """Registration-based proxy only. No manual landmark annotations are available."""
    return all(min(abs(idx + shift - target) for idx in indices) <= tolerance
               for target in prepare.LEVELS)


def profile(source):
    # The raw-volume adapter recreates the development grid for registration only.
    volume = convert.volume(source) if isinstance(source, Path) else prepare.load_volume(source)
    p = anatomy.midsagittal(volume)
    if not np.isfinite(p).all() or not np.ptp(p):
        raise ValueError("Invalid midsagittal profile")
    return p


def _source_digests(source):
    paths = (source, source.with_suffix(".hdr")) if isinstance(source, Path) else (
        source[i] for i in SOURCE)
    chunks = []
    for path in paths:
        with path.open("rb") as f:
            chunks.append(hashlib.file_digest(f, "sha256").digest())
    return b"".join(chunks)


def source_hash(sources, dispatch=map):
    h = hashlib.sha256()
    for key, chunks in zip(sources, dispatch(_source_digests, sources.values()), strict=True):
        h.update(key.encode())
        h.update(chunks)
    return h.hexdigest()


def _against_template(job):
    source, template, valid = job
    ncc, _, dz, pitch = anatomy.register(profile(source), template, valid)
    return dz * anatomy.STEP_Z, ncc, pitch


def load(path):
    record = json.loads(path.read_text())
    if record["digest"] != digest(record["payload"]):
        raise ValueError("Matching record changed")
    return record


def digest(obj):
    return hashlib.sha256(json.dumps(obj, allow_nan=False, sort_keys=True).encode()).hexdigest()


def match(work, stage, sources, dispatch=map):
    """Cache private records, bound to every source slice and the development template."""
    folder = work / "private" / "matching"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stage}.json"
    dev = None if stage == "dev" else load(folder / "dev.json")
    dependency = dict(stage=stage, source=source_hash(sources, dispatch), dev=dev and dev["digest"])
    if path.exists():
        record = load(path)
        payload = record["payload"]
        if payload["dependency"] != dependency or list(payload["cases"]) != list(sources):
            raise ValueError("Matching inputs changed. Start a fresh run.")
        return payload["cases"], record["digest"]

    payload = dict(dependency=dependency, cases={})
    if dev is None:
        fit = anatomy.match_levels(list(dispatch(profile, sources.values())))
        payload.update(template=fit["template"].tolist(), valid=fit["template_valid"].tolist())
        results = zip(fit["level_shift"], fit["ncc"], fit["pitch"], strict=True)
    else:
        template = np.asarray(dev["payload"]["template"], dtype=np.float32)
        valid = np.asarray(dev["payload"]["valid"], dtype=bool)

        results = dispatch(_against_template, ((source, template, valid) for source in sources.values()))

    for key, (shift, ncc, pitch) in zip(sources, results, strict=True):
        if not np.isfinite([shift, ncc, pitch]).all() or ncc <= -1 or int(shift) != shift:
            raise ValueError("Registration failed. Inspect the source stack.")
        shift = int(shift)
        indices = levels(shift)
        payload["cases"][key] = dict(shift=shift, levels=list(indices), ncc=float(ncc), pitch=float(pitch),
                                    boundary=indices[0] != TEMPLATE_LEVELS[0] - shift,
                                    covered=covered(indices, shift))
    checksum = digest(payload)
    with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as out:
        json.dump(dict(payload=payload, digest=checksum), out, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)
    return payload["cases"], checksum
