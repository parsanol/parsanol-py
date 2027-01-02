"""The compiled mask step releases the GIL around the engine work (parsanol-py#205).

On a GIL build the PyO3 step path used to hold the interpreter across
`mask_step` / `mask_advance` / `mask_advance_forced`: separate Python
threads stepping separate `MaskSession` handles serialised on the GIL
even though the engine sessions are independent. The binding now detaches
around the pure-engine portion of every step (the tracked mask build and
wire write, the direct-path write, the forced run), keeping the wire
byte-identical.

`_gil_released_during` is a deterministic assertion: a second Python
thread blocks on a gate that the main thread opens immediately before the
call. With the GIL held across the call the thread cannot run until the
call returns (`seen` is still unset); when the binding releases the GIL
the thread wakes and sets `seen` before the main thread re-attaches.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

from parsanol import _ffi
from parsanol.canonical import checksum_hex
from parsanol._ffi import (
    mask_advance,
    mask_advance_forced,
    mask_available,
    mask_free,
    mask_open,
    mask_step,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
JSON_FIXTURE = FIXTURES / "constrain_json.json"
FORCED_FIXTURE = FIXTURES / "constrain_forced.json"
ENTRY = "main"
DOC = ('{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, '
       '"deep": [true, null]}, "beta": "text"}')
# Nested arrays make a whole-prefix step take milliseconds (the session
# reparses the prefix's structure); the deep prefix is a valid JSON prefix.
DEEP_PREFIX = "[" * 10000


def require_native() -> None:
    if _ffi._native is None:
        pytest.skip("the compiled binding is not built in this install")
    try:
        version = _ffi.engine_version()
    except Exception:  # noqa: BLE001 - no engine in this environment
        pytest.skip("no native engine in this environment")
    if not _ffi._native_eligible(None, version):
        pytest.skip("the compiled binding does not match the loaded engine")


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def bench_vocab(size: int) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    fillers = [f"zz{index:06d}" for index in range(size - 256)]
    return [(index, text) for index, text in enumerate(chars + fillers)]


def dense_artifact() -> str:
    """A one-rule artifact allowing every byte: the first step's mask has
    a nonzero word for every 32-token word of the vocabulary, so the
    engine stops sparse tracking and the next step takes the direct
    `mask_for_wire_into` path."""
    envelope = json.loads(FORCED_FIXTURE.read_text(encoding="utf-8"))
    envelope = {
        key: value
        for key, value in envelope.items()
        if key not in ("entries", "source", "tests", "docs", "checksum")
    }
    envelope["entries"] = {
        ENTRY: {
            "root": "main",
            "grammar": {
                "atoms": [
                    {"Re": {"pattern": "[\\x00-\\xff]"}},
                    {
                        "Repetition": {
                            "atom": 0,
                            "min": 0,
                            "max": None,
                            "tag": "Repetition",
                        }
                    },
                ],
                "root": 1,
            },
            "bindings": [],
        }
    }
    envelope["checksum"] = checksum_hex(envelope)
    return json.dumps(envelope)


def gil_released_during(call) -> bool:
    """Whether another Python thread ran while `call()` executed in C.

    The worker enters `gate.wait()` (releasing the GIL) before the main
    thread opens the gate; with the switch interval widened no automatic
    handoff happens between `gate.set()` and the return of `call()`, so
    `seen` is set during the call only when the C entry itself releases
    the GIL.
    """
    gate = threading.Event()
    ready = threading.Event()
    seen = threading.Event()

    def worker() -> None:
        ready.set()
        gate.wait()
        seen.set()

    thread = threading.Thread(target=worker)
    previous = sys.getswitchinterval()
    sys.setswitchinterval(10.0)
    try:
        thread.start()
        assert ready.wait(5.0)
        # After `ready.wait()` returns the worker has blocked in
        # `gate.wait()` (it released the GIL to let the main thread run).
        gate.set()
        call()
        return seen.is_set()
    finally:
        sys.setswitchinterval(previous)
        thread.join(5.0)


def test_a_mask_step_releases_the_gil() -> None:
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    handle = mask_open(artifact, ENTRY, bench_vocab(2048))
    try:
        assert type(handle) is _ffi._native.MaskSession
        assert gil_released_during(lambda: mask_step(handle, DEEP_PREFIX))
    finally:
        mask_free(handle)


def test_mask_advance_releases_the_gil() -> None:
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    handle = mask_open(artifact, ENTRY, bench_vocab(2048))
    try:
        mask_step(handle, DEEP_PREFIX)
        assert gil_released_during(lambda: mask_advance(handle, "["))
    finally:
        mask_free(handle)


def test_mask_advance_forced_releases_the_gil() -> None:
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    handle = mask_open(artifact, ENTRY, bench_vocab(2048))
    try:
        mask_step(handle, DEEP_PREFIX)
        assert gil_released_during(lambda: mask_advance_forced(handle, None, 256))
    finally:
        mask_free(handle)


def test_the_direct_path_step_releases_the_gil() -> None:
    require_native()
    require_mask()
    handle = mask_open(dense_artifact(), ENTRY, bench_vocab(32768))
    try:
        prefix = "a" * 10000
        first = mask_step(handle, prefix)
        # Every token is allowed and the wire is dense: the first step
        # turns sparse tracking off, so the next step takes the direct
        # buffer-writing path (`mask_for_wire_into`).
        assert len(first) == 4096 and all(first)
        second_holder: list[bytes] = []

        def direct_step() -> None:
            second_holder.append(mask_step(handle, prefix))

        assert gil_released_during(direct_step)
        assert second_holder and second_holder[0] == first
    finally:
        mask_free(handle)


def test_separate_sessions_from_threads_match_the_serial_wires() -> None:
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = bench_vocab(2048)
    prefixes = []
    text = ""
    for byte in DOC.encode("utf-8")[:24]:
        prefixes.append(text)
        text += chr(byte)
    reference_handle = mask_open(artifact, ENTRY, vocab)
    try:
        expected = [mask_step(reference_handle, prefix) for prefix in prefixes]
    finally:
        mask_free(reference_handle)
    errors: list[BaseException] = []
    results: dict[int, list[bytes]] = {}

    def worker(index: int) -> None:
        try:
            handle = mask_open(artifact, ENTRY, vocab)
            try:
                results[index] = [mask_step(handle, prefix) for prefix in prefixes]
            finally:
                mask_free(handle)
        except BaseException as error:  # pragma: no cover - failure reporting
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors[0]
    assert len(results) == 4
    for wires in results.values():
        assert wires == expected
