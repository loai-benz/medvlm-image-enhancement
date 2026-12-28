"""Time full synthetic MRI preprocessing without accessing scans or a model."""
from pathlib import Path
import json
import hashlib
import tempfile
from time import perf_counter

from dementia.nine import cpu


def synthetic_cases(root, count):
    import numpy as np
    from PIL import Image
    from dementia.nine.data import Case, LEVELS

    cases = []
    y, x = np.ogrid[-1:1:248j, -1:1:496j]
    for i in range(count):
        paths = []
        for j in range(len(LEVELS)):
            r = ((x - .005*i)/.69)**2 + (y/(.87 - .01*j))**2
            image = np.where(r < 1, np.where(r < .76, 148 + x*25 + j, 197), 0)
            path = root / f"{i}-{j}.jpg"
            Image.fromarray(image.astype("uint8")).save(path, quality=90)
            paths.append(path)
        cases.append(Case(f"synthetic-{i}", tuple(paths), False))
    return cases


def benchmark(work, source, count=12):
    from dementia.nine.cache import atomic_file, prepared, verified
    from dementia.nine.conditions import CONDITIONS

    folder = work / "private"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    cpus, available = cpu.resources()
    times = {}
    with tempfile.TemporaryDirectory(dir=folder, prefix="synthetic-") as tmp:
        root = Path(tmp)
        cases = synthetic_cases(root, count)
        reference = None
        for n in cpu.candidates(cpus, available):
            # Fresh directory for every measurement. No warm-cache shortcuts.
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                start = perf_counter()
                with cpu.pool(n) as dispatch:
                    files = prepared(cases, CONDITIONS[1:], Path(scratch), source, dispatch)
                times[n] = round(perf_counter() - start, 4)
                print(f"{n} workers, {times[n]} seconds", flush=True)
                pixels = []
                for entry in files:
                    with verified(entry) as archive:
                        for name in CONDITIONS[1:]:
                            image = archive[name]
                            pixels.append((name, image.shape, image.dtype.str,
                                           hashlib.sha256(image.tobytes()).digest()))
                if reference is None:
                    reference = pixels
                elif pixels != reference:
                    raise ValueError(f"Pixel mismatch using {n} workers")
    result = dict(source=source, cpus=cpus, available_mib=available, cases=count,
                  conditions=len(CONDITIONS)-1, seconds=times, workers=min(times, key=times.get))
    with atomic_file(folder / "cpu_benchmark.json") as f:
        f.write(json.dumps(result, indent=2).encode())
    print(json.dumps(result, indent=2))
    return result
