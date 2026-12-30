#!/usr/bin/env python3
"""Thread scaling of the compiled PyO3 binding on free-threaded CPython.

measures the wall-clock speedup of separate sessions/parse calls across
threads: `parse_shaped` (the engine call is detached; the Python object
build runs without the GIL on a free-threaded interpreter) and the
constrained-decoding mask session (`mask_open` per thread, `mask_step` +
`mask_advance`). The same script runs on a GIL build for the baseline
column — there the mask steps serialize on the GIL and the parse call
only scales in its detached engine phase.

Usage: python benchmarks/pyo3_free_threaded.py [--rounds 5] [--doc-items 800]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

from parsanol import PargArtifact, _ffi
from parsanol._ffi import mask_advance, mask_free, mask_open, mask_step

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
JSON_FIXTURE = FIXTURES / "constrain_json.json"
ENTRY = "main"
DOC = ('{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, '
       '"deep": [true, null]}, "beta": "text"}')
MASK_PREFIX = DOC[:160]


def run_tasks(tasks, workers: int, session_factory=None) -> float:
    """Run `tasks` across `workers` threads; wall seconds.

    Each worker gets its own session (when `session_factory` is given). The
    sessions are opened before the timer starts so the measurement covers the
    per-task work only, not session setup.
    """
    index = [0]
    lock = threading.Lock()
    barrier = threading.Barrier(workers)
    sessions = (
        [session_factory() for _ in range(workers)]
        if session_factory is not None
        else [None] * workers
    )
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        try:
            barrier.wait()
            while True:
                with lock:
                    i = index[0]
                    if i >= len(tasks):
                        return
                    index[0] += 1
                tasks[i](sessions[worker_id])
        except BaseException as error:  # pragma: no cover - failure reporting
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(workers)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    if errors:
        raise errors[0]
    if session_factory is not None:
        for session in sessions:
            try:
                mask_free(session)
            except Exception:  # noqa: BLE001 - cleanup
                pass
    return elapsed


def interleaved_speedup(tasks, workers: int, rounds: int, session_factory=None):
    """Median per-round (1-thread time / workers-thread time) and medians."""
    ratios = []
    single = []
    multi = []
    for _ in range(rounds):
        t1 = run_tasks(tasks, 1, session_factory)
        tn = run_tasks(tasks, workers, session_factory)
        single.append(t1)
        multi.append(tn)
        ratios.append(t1 / tn)
    return (
        statistics.median(ratios),
        statistics.median(single),
        statistics.median(multi),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--doc-items", type=int, default=800)
    parser.add_argument("--parse-tasks", type=int, default=16)
    parser.add_argument("--mask-tasks", type=int, default=128)
    parser.add_argument("--mask-steps", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if _ffi._native is None or not _ffi._native_eligible(None, _ffi.engine_version()):
        print("the compiled binding does not serve this install", file=sys.stderr)
        return 2
    gc.disable()
    gil_enabled = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    print(f"python {sys.version.split()[0]} | gil enabled: {gil_enabled} | "
          f"cpus: {os.cpu_count()} | load: {[round(x, 1) for x in os.getloadavg()]}")

    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    items = [
        {"k": f"k{i}", "v": [i, i * 2, {"deep": [True, None, f"s{i}"]}]}
        for i in range(args.doc_items)
    ]
    document = json.dumps(items)
    artifact.parse(document, ENTRY)  # warm the grammar cache
    parse_tasks = [
        (lambda _session, doc=document: artifact.parse(doc, ENTRY))
        for _ in range(args.parse_tasks)
    ]
    speedup, single, multi = interleaved_speedup(
        parse_tasks, args.workers, args.rounds
    )
    print(f"parse ({len(document)} B doc, {args.parse_tasks} tasks): "
          f"1-thread {single * 1e3:.0f} ms, {args.workers}-thread {multi * 1e3:.0f} ms "
          f"(medians), speedup {speedup:.2f}x (median of {args.rounds} interleaved rounds)")

    artifact_json = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = [(i, chr(i)) for i in range(256)]
    vocab += [(256 + i, f"zz{i:04d}") for i in range(2048 - 256)]
    chars = list(MASK_PREFIX)
    steps_per_task = args.mask_steps

    def mask_task(session):
        for _ in range(steps_per_task // len(chars) + 1):
            mask_step(session, "")
            for char in chars:
                mask_advance(session, char)

    mask_tasks = [mask_task for _ in range(args.mask_tasks)]
    speedup, single, multi = interleaved_speedup(
        mask_tasks, args.workers, args.rounds,
        session_factory=lambda: mask_open(artifact_json, ENTRY, vocab),
    )
    print(f"mask ({args.mask_tasks} tasks x {args.mask_steps} advances, vocab 2048): "
          f"1-thread {single * 1e3:.0f} ms, {args.workers}-thread {multi * 1e3:.0f} ms "
          f"(medians), speedup {speedup:.2f}x (median of {args.rounds} interleaved rounds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
