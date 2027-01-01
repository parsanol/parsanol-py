"""The mask step's binding diet (parsanol-rs#1079, parsanol-py#162).

`mask_step` resolves ONE stepper per (library, handle, thread): the typed
entry, the handle pointer, the out_len cell and its pointer, the mask
buffer and its pointer are built once, so a step is a single ctypes call
into `parsanol_mask_step_into` plus the wire copy. Everything the diet
hoisted out of the call is setup only — the WIRE may not move. These pins
hold it to the allocating `parsanol_mask_step` ABI, an independent engine
entry with none of the binding's buffer logic.
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import pytest

from parsanol import _ffi
from parsanol._ffi import (
    NativeContext,
    ParsanolError,
    mask_available,
    mask_free,
    mask_open,
    mask_step,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
JSON = FIXTURES / "constrain_json.json"
ENTRY = "main"


@pytest.fixture(scope="module", autouse=True)
def _ctypes_binding():
    """This module pins the ctypes binding's own diet (the shipped
    fallback): drive it with the compiled binding disabled. Module-scoped
    so it is active before the module-scoped fixtures below open their
    handles. The compiled path's parity with it is pinned in
    test_pyo3_binding.py."""
    saved = _ffi._native
    _ffi._native = None
    try:
        yield
    finally:
        _ffi._native = saved

# The official constrained-decoding bench's trajectory and vocabulary
# shape (rs#733): 256 single-char head tokens plus distinct json-inert
# fillers, at the receipt's two vocabulary sizes — the 32k wire is 4 KiB
# (exactly the starter buffer) and the 128k wire is 16 KiB (one growth).
DOC = ('{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, '
       '"deep": [true, null]}, "beta": "text"}')
VOCABS = (32768, 131072)


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def bench_vocab(size: int) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    fillers: list[str] = []
    while len(chars) + len(fillers) < size:
        fillers.append(f"zz{len(fillers):06d}")
    return [(n, text) for n, text in enumerate(chars + fillers)]


def allocating_wire(lib, handle: int, prefix: bytes) -> bytes:
    """The reference wire: the ALLOCATING `parsanol_mask_step` entry,
    read and freed per call."""
    step = _ffi._typed_fn(
        lib, "parsanol_mask_step",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)],
        ctypes.c_int,
    )
    free = _ffi._typed_fn(lib, "parsanol_parg_free", [ctypes.c_void_p], None)
    out = ctypes.c_void_p()
    out_len = ctypes.c_size_t()
    rc = step(ctypes.c_void_p(handle), prefix, len(prefix),
              ctypes.byref(out), ctypes.byref(out_len))
    assert rc == 0, _ffi._last_error()
    try:
        return ctypes.string_at(out, out_len.value)
    finally:
        free(ctypes.c_void_p(out.value))


def key_of(lib, handle: int) -> tuple[int, int, int]:
    return (id(lib), handle, _ffi._thread_id())


def drop_cache(lib, handle: int) -> None:
    key = key_of(lib, handle)
    _ffi._MASK_STEPPERS.pop(key, None)
    _ffi._MASK_BUFFERS.pop(key, None)


def walk_prefixes() -> list[str]:
    """A forward walk down the trajectory, the rewinds back up it, a
    replayed prefix, and a divergent branch."""
    forward: list[str] = []
    text = ""
    for byte in DOC.encode("utf-8")[:24]:
        forward.append(text)
        text += chr(byte)
    return (forward + list(reversed(forward[:12])) + [forward[3], forward[3]]
            + ['{"key": 1, "value": [10, 20', "[1", "[1, 2]", "zz"])


@pytest.fixture(scope="module", params=VOCABS, ids=("32k", "128k"))
def mask_at(request):
    """One mask handle per receipt vocabulary size for the whole module:
    `mask_open` builds the engine's token index (seconds at 128k), so the
    tests share a handle instead of reopening one each."""
    require_mask()
    artifact = JSON.read_text(encoding="utf-8")
    handle = mask_open(artifact, ENTRY, bench_vocab(request.param))
    yield handle, request.param
    mask_free(handle)
    drop_cache(_ffi.load(), handle)


def test_the_stepper_wire_is_the_allocating_wire_across_a_walk(mask_at) -> None:
    """Byte-identical masks at every step of the walk — both receipt
    vocabulary sizes, for a str prefix and a bytes prefix."""
    handle, vocab_size = mask_at
    lib = _ffi.load()
    for text in walk_prefixes():
        data = text.encode("utf-8")
        expected = allocating_wire(lib, handle, data)
        assert isinstance(expected, bytes)
        got = mask_step(handle, text)
        assert got == expected, f"str prefix {text!r}"
        assert isinstance(got, bytes)
        assert mask_step(handle, data) == expected, f"bytes prefix {text!r}"
        # the wire covers the whole vocabulary, in u32 words
        assert len(got) % 4 == 0
        assert len(got) * 8 >= vocab_size
    # the masks are live, not a zeroed buffer: the empty prefix allows the
    # object opener and disallows a filler token
    at_root = mask_step(handle, "")
    assert (at_root[ord("{") // 8] >> (ord("{") % 8)) & 1, "{ opens the document"
    filler_id = 256
    assert (at_root[filler_id // 8] >> (filler_id % 8)) & 1 == 0, "a filler never starts it"


def test_one_stepper_one_buffer_per_key_and_the_buffer_grows_at_most_once(mask_at) -> None:
    """The 32k wire IS the 4 KiB starter buffer and the 128k wire outgrows
    it exactly once; either way the stepper and the buffer are the same
    objects call after call — the diet's whole point."""
    handle, vocab_size = mask_at
    lib = _ffi.load()
    drop_cache(lib, handle)
    assert len(mask_step(handle, "")) == vocab_size // 8
    key = key_of(lib, handle)
    assert key in _ffi._MASK_STEPPERS and key in _ffi._MASK_BUFFERS
    assert len(_ffi._MASK_BUFFERS[key]) == vocab_size // 8, "one buffer, the wire's width"
    stepper, buffer = _ffi._MASK_STEPPERS[key], _ffi._MASK_BUFFERS[key]
    for text in ("", "{", '{"key', '{"key": 1'):
        assert mask_step(handle, text) == allocating_wire(lib, handle, text.encode("utf-8"))
    assert _ffi._MASK_STEPPERS[key] is stepper, "no rebuild per call"
    assert _ffi._MASK_BUFFERS[key] is buffer, "no reallocation per call"


def test_the_stepper_wire_through_a_native_context() -> None:
    """A NativeContext resolves its own stepper (its library is its own
    key) and answers the same wire down the whole walk."""
    require_mask()
    artifact = JSON.read_text(encoding="utf-8")
    context = NativeContext()
    lib = context.load()
    handle = context.mask_open(artifact, ENTRY, bench_vocab(2048))
    try:
        for text in walk_prefixes():
            data = text.encode("utf-8")
            expected = allocating_wire(lib, handle, data)
            assert context.mask_step(handle, text) == expected, f"str prefix {text!r}"
            assert context.mask_step(handle, data) == expected, f"bytes prefix {text!r}"
    finally:
        context.mask_free(handle)
        drop_cache(lib, handle)


def test_each_thread_steps_its_own_buffer() -> None:
    """Threads never share a mask buffer: threads stepping one handle all
    produce the reference wire, and each owns its cache entry."""
    require_mask()
    artifact = JSON.read_text(encoding="utf-8")
    lib = _ffi.load()
    handle = mask_open(artifact, ENTRY, bench_vocab(2048))
    texts = ("", "{", '{"key', '{"key": 1')
    expected = [allocating_wire(lib, handle, text.encode("utf-8")) for text in texts]
    seen: dict[int, list[bytes]] = {}
    errors: list[BaseException] = []
    # a barrier keeps all three thread states alive at once: CPython hands
    # a new thread the ident of a dead one
    barrier = threading.Barrier(3)

    def worker() -> None:
        try:
            barrier.wait()
            wires = [mask_step(handle, text) for text in texts]
            seen[_ffi._thread_id()] = wires
        except BaseException as error:  # pragma: no cover - failure reporting
            errors.append(error)

    try:
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, errors[0]
        assert len(seen) == 3, "one buffer per thread"
        for wires in seen.values():
            assert wires == expected
        keys = [key for key in _ffi._MASK_BUFFERS if key[0] == id(lib) and key[1] == handle]
        assert len(keys) == 3, keys
        assert len({key[2] for key in keys}) == 3
    finally:
        mask_free(handle)
        for key in [key for key in list(_ffi._MASK_BUFFERS)
                    if key[0] == id(lib) and key[1] == handle]:
            _ffi._MASK_BUFFERS.pop(key, None)
            _ffi._MASK_STEPPERS.pop(key, None)


def test_mask_free_drops_the_cache_entries_of_every_thread() -> None:
    """A freed ctypes handle leaves no (library, handle, thread) cache
    entry behind. Handles are opaque pointers: the allocator can hand a
    freed handle's address to the next mask_open, and a stale main-thread
    entry then shows up as a fourth key in a three-thread test
    (test_each_thread_steps_its_own_buffer failed 4 == 3 on windows-2022
    and qemu-armv7l)."""
    require_mask()
    artifact = JSON.read_text(encoding="utf-8")
    lib = _ffi.load()
    handle = mask_open(artifact, ENTRY, bench_vocab(2048))
    barrier = threading.Barrier(2)

    def worker() -> None:
        barrier.wait()
        mask_step(handle, "{")

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    mask_step(handle, "{")
    matching = [key for key in _ffi._MASK_BUFFERS
                if key[0] == id(lib) and key[1] == handle]
    assert len(matching) == 3, matching
    mask_free(handle)
    for cache in (_ffi._MASK_BUFFERS, _ffi._MASK_STEPPERS, _ffi._MASK_ADVANCERS):
        assert [key for key in cache
                if key[0] == id(lib) and key[1] == handle] == []


def test_an_evicted_or_replaced_buffer_entry_is_adopted() -> None:
    """The buffer store stays authoritative: an evicted entry is
    recreated, a caller-swapped wider buffer is adopted (and keeps the
    wire), and a too-narrow one grows on the next step."""
    require_mask()
    artifact = JSON.read_text(encoding="utf-8")
    lib = _ffi.load()
    handle = mask_open(artifact, ENTRY, bench_vocab(32768))
    try:
        assert mask_step(handle, "{") == allocating_wire(lib, handle, b"{")
        key = key_of(lib, handle)
        # evicted: the next step recreates it
        _ffi._MASK_BUFFERS.pop(key)
        assert mask_step(handle, "{") == allocating_wire(lib, handle, b"{")
        assert key in _ffi._MASK_BUFFERS
        # replaced by a wider buffer: adopted, not reallocated
        wider = ctypes.create_string_buffer(8192)
        _ffi._MASK_BUFFERS[key] = wider
        assert mask_step(handle, '{"key') == allocating_wire(lib, handle, b'{"key')
        assert _ffi._MASK_BUFFERS[key] is wider
        # replaced by a too-narrow buffer: grown to the wire's length
        _ffi._MASK_BUFFERS[key] = ctypes.create_string_buffer(16)
        assert mask_step(handle, "{") == allocating_wire(lib, handle, b"{")
        assert len(_ffi._MASK_BUFFERS[key]) == 32768 // 8
    finally:
        mask_free(handle)
        drop_cache(lib, handle)


def test_a_refused_step_raises_the_engine_error() -> None:
    """A failed step raises ParsanolError (never a bare integer return or
    a silent short wire) — the error branch the diet kept."""
    require_mask()
    try:
        with pytest.raises(ParsanolError):
            mask_step(0, "anything")
    finally:
        drop_cache(_ffi.load(), 0)


def test_an_older_cdylib_keeps_the_allocating_wire(monkeypatch) -> None:
    """Without `parsanol_mask_step_into` (pre-1.8.23) the stepper takes the
    allocating entry and the wire does not move."""
    require_mask()
    lib = _ffi.load()
    if not hasattr(lib, "parsanol_mask_step_into"):
        pytest.skip("the loaded libparsanol predates parsanol_mask_step_into")
    artifact = JSON.read_text(encoding="utf-8")
    handle = mask_open(artifact, ENTRY, bench_vocab(2048))
    real_typed_fn = _ffi._typed_fn

    def without_step_into(lib_, name, argtypes, restype):
        return None if name == "parsanol_mask_step_into" else real_typed_fn(
            lib_, name, argtypes, restype)

    try:
        drop_cache(lib, handle)
        monkeypatch.setattr(_ffi, "_typed_fn", without_step_into)
        for text in ("", "{", '{"key'):
            assert mask_step(handle, text) == allocating_wire(lib, handle, text.encode("utf-8"))
        assert key_of(lib, handle) in _ffi._MASK_STEPPERS
        monkeypatch.undo()
        # the cached allocating stepper keeps answering the same wire
        assert mask_step(handle, "{") == allocating_wire(lib, handle, b"{")
    finally:
        monkeypatch.undo()
        mask_free(handle)
        drop_cache(lib, handle)
