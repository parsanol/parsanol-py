"""Free-threaded CPython checks (parsanol-py#183).

These run on the free-threaded CI leg (CPython 3.14t) and skip on a GIL
build. They pin the two properties the free-threaded build adds:

* the compiled module declares `gil_used = false` (PyO3 writes the
  `Py_MOD_GIL_NOT_USED` slot): importing it must leave the GIL disabled;
* separate parse calls, mask sessions and VM sessions run in parallel
  across threads (a conservative sanity floor here; the measured scaling
  is recorded in `benchmarks/receipts/2026-12-30-pyo3-followups.md`).
"""

from __future__ import annotations

import gc
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from parsanol import PargArtifact, VmSession, _ffi
from parsanol._ffi import mask_advance, mask_available, mask_free, mask_open, mask_step

FIXTURES = Path(__file__).resolve().parent / "fixtures"
JSON_FIXTURE = FIXTURES / "constrain_json.json"
ENTRY = "main"
DOC = ('{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, '
       '"deep": [true, null]}, "beta": "text"}')

FREE_THREADED = hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
pytestmark = pytest.mark.skipif(
    not FREE_THREADED, reason="requires free-threaded CPython"
)


def require_extension() -> None:
    if _ffi._native is None:
        pytest.skip("the compiled binding is not built in this install")
    try:
        version = _ffi.engine_version()
    except Exception:  # noqa: BLE001 - no engine in this environment
        pytest.skip("no native engine in this environment")
    if not _ffi._native_eligible(None, version):
        pytest.skip("the compiled binding does not match the loaded engine")


def json_artifact() -> PargArtifact:
    return PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))


def run_tasks(tasks, workers: int, session_factory=None) -> float:
    """Run `tasks` across `workers` threads; wall seconds.

    Sessions are opened before the timer starts so the measurement covers
    the per-task work only.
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


def interleaved_speedup(tasks, workers: int, rounds: int = 2, session_factory=None) -> float:
    ratios = []
    for _ in range(rounds):
        single = run_tasks(tasks, 1, session_factory)
        parallel = run_tasks(tasks, workers, session_factory)
        ratios.append(single / parallel)
    return statistics.median(ratios)


def test_importing_the_extension_keeps_the_gil_disabled() -> None:
    require_extension()
    assert sys._is_gil_enabled() is False
    # A module without the Py_MOD_GIL_NOT_USED declaration re-enables the
    # GIL at import and warns (RuntimeWarning); importing in a fresh
    # interpreter with warnings as errors must leave the GIL disabled.
    code = "import sys, parsanol._native; assert sys._is_gil_enabled() is False"
    done = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-c", code],
        capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr


def test_parse_calls_scale_across_threads() -> None:
    require_extension()
    if (os.cpu_count() or 1) < 4:
        pytest.skip("needs 4 CPUs to measure 4-thread scaling")
    gc.disable()
    try:
        artifact = json_artifact()
        items = [
            {"k": f"k{i}", "v": [i, i * 2, {"deep": [True, None, f"s{i}"]}]}
            for i in range(400)
        ]
        document = json.dumps(items)
        artifact.parse(document, ENTRY)  # warm the grammar cache
        tasks = [
            (lambda _session, doc=document: artifact.parse(doc, ENTRY))
            for _ in range(12)
        ]
        speedup = interleaved_speedup(tasks, 4, rounds=2)
        assert speedup >= 1.5, f"4-thread parse speedup {speedup:.2f}x"
    finally:
        gc.enable()


def test_mask_sessions_scale_across_threads() -> None:
    require_extension()
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")
    if (os.cpu_count() or 1) < 4:
        pytest.skip("needs 4 CPUs to measure 4-thread scaling")
    gc.disable()
    try:
        artifact_json = JSON_FIXTURE.read_text(encoding="utf-8")
        vocab = [(i, chr(i)) for i in range(256)]
        vocab += [(256 + i, f"zz{i:04d}") for i in range(2048 - 256)]
        prefix = list(DOC[:96])

        def mask_task(session) -> None:
            for _ in range(3):
                mask_step(session, "")
                for char in prefix:
                    mask_advance(session, char)

        tasks = [mask_task for _ in range(16)]
        speedup = interleaved_speedup(
            tasks, 4, rounds=2,
            session_factory=lambda: mask_open(artifact_json, ENTRY, vocab),
        )
        assert speedup >= 1.5, f"4-thread mask speedup {speedup:.2f}x"
    finally:
        gc.enable()


def test_vm_sessions_edit_concurrently_on_threads() -> None:
    require_extension()
    artifact = json_artifact()
    grammar = artifact._grammar_json(ENTRY)
    expected = artifact.parse(DOC, ENTRY)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []
    results = [False] * 4

    def worker(index: int) -> None:
        try:
            session = VmSession(grammar)
            barrier.wait()
            assert session.parse(DOC) == expected
            find = '"value": [10, 20, 30]'
            replacement = f'"value": [{index}, 20, 30]'
            offset = DOC.index(find)
            edited = DOC[:offset] + replacement + DOC[offset + len(find):]
            tree = session.parse_with_edit(
                edited, offset, len(find), len(replacement)
            )
            assert tree == artifact.parse(edited, ENTRY)
            assert session.stats()["cold"] is False
            session.close()
            results[index] = True
        except BaseException as error:  # pragma: no cover - failure reporting
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors[0]
    assert all(results)
