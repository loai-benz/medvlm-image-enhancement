"""Process limits and ordered participant-level CPU work for the MRI study."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing
import os
from pathlib import Path


def limit_threads():
    # Spawned interpreters must see these before importing NumPy.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"


def resources():
    """Honor Linux affinity and cgroup quotas, including shared Colab runtimes."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    available = None
    try:
        line = next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
        available = int(line.split()[1]) // 1024
    except (OSError, StopIteration, ValueError):
        pass
    root = Path("/sys/fs/cgroup")
    try:
        quota, period = (root / "cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    try:
        remaining = int((root / "memory.max").read_text()) - int((root / "memory.current").read_text())
        available = min(available, remaining >> 20) if available is not None else remaining >> 20
    except (OSError, ValueError):
        pass
    return count, available


def candidates(cpus, available_mib):
    # Reserve 1 GiB for the coordinator and allow 512 MiB per worker.
    mem_limit = 1 if available_mib is None else (available_mib - 1024) // 512
    return [n for n in (1, 2, 4, 6) if n <= max(1, min(cpus, mem_limit))]


@contextmanager
def pool(workers):
    if workers == 1:
        yield map
    else:
        limit_threads()
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            # map yields in input order. Workers return paths and small metadata only.
            yield executor.map
