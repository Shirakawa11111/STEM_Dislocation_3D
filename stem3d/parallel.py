"""Order-preserving parallel map over worker processes.

Each task runs the same single-threaded numerical code in its own process as it
would in a serial run, so results do not depend on the number of workers.
Results and printed output are returned in input order.

``STEM3D_WORKERS`` sets the number of worker processes; the default is the
number of CPU cores, and ``1`` runs every task in the calling process.
"""

from __future__ import annotations

import atexit
import io
import multiprocessing
import os
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from typing import Any

WORKERS_ENV = "STEM3D_WORKERS"

_pool: ProcessPoolExecutor | None = None


def configured_workers() -> int:
    value = os.environ.get(WORKERS_ENV, "").strip()
    if value:
        workers = int(value)
        if workers < 1:
            raise ValueError(f"{WORKERS_ENV} must be a positive integer")
        return workers
    return os.cpu_count() or 1


def _initialize_worker() -> None:
    # Tasks never start pools of their own.
    os.environ[WORKERS_ENV] = "1"


def _run_captured(func: Callable[[Any], Any], item: Any) -> tuple[Any, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = func(item)
    return result, out.getvalue(), err.getvalue()


def _executor() -> ProcessPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ProcessPoolExecutor(
            configured_workers(),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_worker,
        )
    return _pool


@atexit.register
def shutdown() -> None:
    """Stop the worker processes; a later call to ``parallel_map`` restarts them."""
    global _pool
    if _pool is not None:
        _pool.shutdown(cancel_futures=True)
        _pool = None


def parallel_map(func: Callable[[Any], Any], items: Iterable[Any]) -> list[Any]:
    """Return ``[func(item) for item in items]``, computed in worker processes.

    ``func`` must be a module-level function and every item must be picklable.
    Output printed by a task is written to this process's stdout and stderr
    after the task finishes, in input order.
    """
    items = list(items)
    if min(configured_workers(), len(items)) <= 1:
        return [func(item) for item in items]
    results = []
    for result, out, err in _executor().map(partial(_run_captured, func), items):
        sys.stdout.write(out)
        sys.stderr.write(err)
        results.append(result)
    sys.stdout.flush()
    return results
