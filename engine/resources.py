"""CPU and memory budgets for independent work in the Linux engine."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MIB = 1024**2


def cpu_threads():
    return len(os.sched_getaffinity(0))


def available_memory():
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("The Festival engine could not read available memory.")


def worker_count(tasks, *, memory_per_worker=0, headroom=256 * MIB):
    workers = min(cpu_threads(), tasks)
    if memory_per_worker:
        workers = min(workers, (available_memory() - headroom) // memory_per_worker)
    return max(1, workers)


def festival_heap_memory(heap):
    # SIOD and its auxiliary allocations can be substantially larger than
    # the number of cells passed to Festival.
    return heap * 64 + 64 * MIB


def map_tasks(operation, items, *, memory_per_worker=0):
    """Keep the result buffer bounded and preserve input order."""
    workers = worker_count(len(items), memory_per_worker=memory_per_worker)
    if workers == 1:
        yield from map(operation, items)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        size = workers * 2
        for offset in range(0, len(items), size):
            yield from pool.map(operation, items[offset:offset + size])
