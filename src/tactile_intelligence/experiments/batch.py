"""Parallel episode execution. Results keep input order, so output is deterministic."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def default_workers() -> int:
    """Leave two cores free for the rest of the machine."""
    return max(1, (os.cpu_count() or 1) - 2)


def parallel_map[T, R](
    function: Callable[[T], R], items: Iterable[T], workers: int | None = None
) -> list[R]:
    """Map a picklable top-level function over items in separate processes."""
    count = default_workers() if workers is None else workers
    if count <= 1:
        return [function(item) for item in items]
    # Spawn behaves the same on Linux and macOS and never forks MuJoCo state.
    with ProcessPoolExecutor(count, mp_context=get_context("spawn")) as executor:
        return list(executor.map(function, items, chunksize=2))
