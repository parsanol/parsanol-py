"""The pure-Python decode levers for the parse call's shaped-tree wire.

Issue parsanol-py#169 follow-up (2026-12-30). After the binding diet
(parsanol-py#171, 1.8.26.2) the parse call's Python side is the
shaped-tree JSON wire's flatten (`_json_lite.loads`). This harness
measures every pure-Python way left to flatten that wire — interleaved
per round against the runtime's own decoder — so the floor of each is
measured, not assumed:

  _json_lite.loads(wire)        the runtime's flatten (the cell's leg)
  json.loads(wire)              the stdlib decoder (same C scanner)
  tuned container layer         _json.make_scanner over a container layer
                                with inlined fast-path whitespace and a
                                direct dict build (the micro-optimised
                                `_parse_object`/`_parse_array` shape)
  pure-Python find parser       str.find + slicing parser, scanstring only
                                for escaped strings (no C scanner callbacks)
  pickle.loads(tree)            a C decoder building the same objects from
                                a binary wire — the floor a binary wire buys
  gc off: _json_lite.loads      the flatten with cyclic GC disabled
                                (whether GC is a lever at all)

Plus the binding's call floor on the same library:

  ctypes noop (version())       the ctypes call mechanism alone
  ctypes parse+free             the engine's per-thread worker handoff
  ctypes parse+read+decode+free the handoff + the wire's read and decode

Lanes 1k / 100k are `parse_call_bench.docs()`; the wire is the
shaped-tree JSON from `parsanol_parg_parse_prepared` on the same library
and handle. Every decoder is asserted to return the same tree as
`json.loads`.
"""

from __future__ import annotations

import ctypes
import gc
import json
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path

from _json import make_scanner, scanstring

from parsanol import PargArtifact, _ffi
from parsanol._json_lite import loads as lite_loads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parse_call_bench as bench  # noqa: E402

FIX = HERE.parent / "tests" / "fixtures" / "constrain_json.json"

_WS = " \t\n\r"


def _skip_ws(text: str, end: int) -> int:
    length = len(text)
    while end < length and text[end] in _WS:
        end += 1
    return end


def _tuned_object(s_and_end, strict, scan_once, object_hook, object_pairs_hook, memo=None):
    """`_parse_object` with the compact-wire fast path inlined: a char
    check instead of a whitespace call per token, `scanstring` bound
    locally, keys memoised as in the runtime."""
    text, end = s_and_end
    length = len(text)
    if memo is None:
        memo = {}
    memo_get = memo.setdefault
    c = text[end] if end < length else ""
    if c == "}":
        return {}, end + 1
    if c != '"':
        end = _skip_ws(text, end)
        if end >= length or text[end] != '"':
            raise ValueError("Expecting property name enclosed in double quotes")
    end += 1
    result = {}
    scanstring_ = scanstring
    while True:
        key, end = scanstring_(text, end, strict)
        key = memo_get(key, key)
        c = text[end] if end < length else ""
        if c != ":":
            end = _skip_ws(text, end)
            if end >= length or text[end] != ":":
                raise ValueError("Expecting ':' delimiter")
        end += 1
        if end < length and text[end] in _WS:
            end = _skip_ws(text, end + 1)
        try:
            value, end = scan_once(text, end)
        except StopIteration:
            raise ValueError("Expecting value") from None
        result[key] = value
        c = text[end] if end < length else ""
        if c == "}":
            return result, end + 1
        if c != ",":
            end = _skip_ws(text, end)
            if end >= length:
                raise ValueError("Expecting ',' delimiter")
            c = text[end]
            if c == "}":
                return result, end + 1
            if c != ",":
                raise ValueError("Expecting ',' delimiter")
        end += 1
        if end < length and text[end] in _WS:
            end = _skip_ws(text, end + 1)
        if end >= length or text[end] != '"':
            raise ValueError("Expecting property name enclosed in double quotes")
        end += 1


def _tuned_array(s_and_end, scan_once, array_hook=None):
    """`_parse_array` with the compact-wire fast path inlined."""
    text, end = s_and_end
    length = len(text)
    if end >= length:
        raise ValueError("Expecting value")
    if text[end] == "]":
        return [], end + 1
    if text[end] in _WS:
        end = _skip_ws(text, end)
        if end < length and text[end] == "]":
            return [], end + 1
    result = []
    append = result.append
    while True:
        try:
            value, end = scan_once(text, end)
        except StopIteration:
            raise ValueError("Expecting value") from None
        append(value)
        c = text[end] if end < length else ""
        if c == "]":
            return result, end + 1
        if c != ",":
            end = _skip_ws(text, end)
            if end >= length:
                raise ValueError("Expecting ',' delimiter")
            c = text[end]
            if c == "]":
                return result, end + 1
            if c != ",":
                raise ValueError("Expecting ',' delimiter")
        end += 1
        if end < length and text[end] in _WS:
            end = _skip_ws(text, end + 1)


class _TunedContext:
    pass


def _make_tuned_scanner():
    context = _TunedContext()
    context.parse_string = scanstring
    context.parse_object = _tuned_object
    context.parse_array = _tuned_array
    context.parse_int = int
    context.parse_float = float
    context.parse_constant = {
        "NaN": float("nan"),
        "Infinity": float("inf"),
        "-Infinity": float("-inf"),
    }.__getitem__
    context.strict = True
    context.object_hook = None
    context.object_pairs_hook = None
    context.array_hook = None
    context.memo = {}
    return make_scanner(context)


_TUNED_SCAN = _make_tuned_scanner()


def tuned_container_loads(text: str):
    value, end = _TUNED_SCAN(text, _skip_ws(text, 0))
    if _skip_ws(text, end) != len(text):
        raise ValueError("Extra data")
    return value


def _py_value(text: str, i: int, n: int):
    c = text[i]
    if c == "{":
        return _py_object(text, i + 1, n)
    if c == "[":
        return _py_array(text, i + 1, n)
    if c == '"':
        return _py_string(text, i + 1)
    if c == "t":
        if text[i:i + 4] == "true":
            return True, i + 4
        raise ValueError("Expecting value")
    if c == "f":
        if text[i:i + 5] == "false":
            return False, i + 5
        raise ValueError("Expecting value")
    if c == "n":
        if text[i:i + 4] == "null":
            return None, i + 4
        raise ValueError("Expecting value")
    j = i
    if text[j] == "-":
        j += 1
    while j < n and text[j] in "0123456789":
        j += 1
    if j < n and text[j] == ".":
        j += 1
        while j < n and text[j] in "0123456789":
            j += 1
        return float(text[i:j]), j
    if j < n and text[j] in "eE":
        j += 1
        if text[j] in "+-":
            j += 1
        while j < n and text[j] in "0123456789":
            j += 1
        return float(text[i:j]), j
    return int(text[i:j]), j


def _py_string(text: str, i: int):
    j = text.find('"', i)
    if j < 0:
        raise ValueError("Unterminated string")
    if text.find("\\", i, j) < 0:
        return text[i:j], j + 1
    return scanstring(text, i, True)


def _py_object(text: str, i: int, n: int):
    result = {}
    i = _skip_ws(text, i)
    if i < n and text[i] == "}":
        return result, i + 1
    while True:
        i = _skip_ws(text, i)
        if i >= n or text[i] != '"':
            raise ValueError("Expecting property name enclosed in double quotes")
        key, i = _py_string(text, i + 1)
        i = _skip_ws(text, i)
        if i >= n or text[i] != ":":
            raise ValueError("Expecting ':' delimiter")
        i = _skip_ws(text, i + 1)
        value, i = _py_value(text, i, n)
        result[key] = value
        i = _skip_ws(text, i)
        if i >= n:
            raise ValueError("Expecting ',' delimiter")
        c = text[i]
        if c == "}":
            return result, i + 1
        if c != ",":
            raise ValueError("Expecting ',' delimiter")
        i += 1


def _py_array(text: str, i: int, n: int):
    result = []
    append = result.append
    i = _skip_ws(text, i)
    if i < n and text[i] == "]":
        return result, i + 1
    while True:
        i = _skip_ws(text, i)
        value, i = _py_value(text, i, n)
        append(value)
        i = _skip_ws(text, i)
        if i >= n:
            raise ValueError("Expecting ',' delimiter")
        c = text[i]
        if c == "]":
            return result, i + 1
        if c != ",":
            raise ValueError("Expecting ',' delimiter")
        i += 1


def pure_python_loads(text: str):
    """A pure-Python recursive-descent JSON reader: `str.find`/slicing for
    strings, `scanstring` only when an escape is present."""
    n = len(text)
    value, i = _py_value(text, _skip_ws(text, 0), n)
    if _skip_ws(text, i) != n:
        raise ValueError("Extra data")
    return value


def main():
    lane = sys.argv[1] if len(sys.argv) > 1 else "1k"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    text = bench.docs()[lane]

    art = PargArtifact(FIX.read_text(encoding="utf-8"))
    art.parse(text, "main")
    grammar_json = art._grammar_json("main")
    handle = _ffi._grammar_handles[grammar_json]
    lib = _ffi.load()
    parse = lib.parsanol_parg_parse_prepared
    free = lib.parsanol_parg_free
    version = lib.parsanol_version
    version.argtypes = []
    version.restype = ctypes.c_char_p
    hp = ctypes.c_void_p(handle)
    data = text.encode("utf-8")
    p0 = parse(hp, data)
    wire = ctypes.string_at(p0).decode("utf-8")
    free(ctypes.c_void_p(p0))
    tree = json.loads(wire)
    assert lite_loads(wire) == tree
    assert tuned_container_loads(wire) == tree, "tuned container layer mismatch"
    assert pure_python_loads(wire) == tree, "pure-Python parser mismatch"
    pickled = pickle.dumps(tree, protocol=4)

    def flatten():
        return lite_loads(wire)

    def flatten_no_gc():
        gc.disable()
        try:
            return lite_loads(wire)
        finally:
            gc.enable()

    def ctypes_noop():
        return version()

    def ctypes_call():
        p = parse(hp, data)
        free(ctypes.c_void_p(p))

    def ctypes_cell():
        p = parse(hp, data)
        s = ctypes.string_at(p).decode("utf-8")
        free(ctypes.c_void_p(p))
        return s

    legs = [
        ("_json_lite.loads(wire)  -- baseline flatten", flatten),
        ("json.loads(wire)  -- stdlib", lambda: json.loads(wire)),
        ("tuned container layer  (_json.make_scanner)", lambda: tuned_container_loads(wire)),
        ("pure-Python find parser  (no C scanner)", lambda: pure_python_loads(wire)),
        ("pickle.loads(tree)  -- binary-wire floor", lambda: pickle.loads(pickled)),
        ("_json_lite.loads with gc disabled", flatten_no_gc),
        ("ctypes noop  parsanol_version()", ctypes_noop),
        ("ctypes parse+free  (worker handoff)", ctypes_call),
        ("ctypes parse+read+decode+free", ctypes_cell),
    ]
    print(f"# lane={lane} input={len(text)} wire={len(wire)} rounds={rounds} "
          f"iters={iters} py={sys.version.split()[0]}", flush=True)
    print("# " + subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()[-46:],
          flush=True)
    for _, fn in legs:
        fn()
    tt = time.thread_time_ns
    samples = {name: [] for name, _ in legs}
    for _ in range(rounds):
        for name, fn in legs:
            t0 = tt()
            for _ in range(iters):
                fn()
            samples[name].append((tt() - t0) / iters)
    for name, _ in legs:
        xs = samples[name]
        print(f"  {name:<46} cpu-min {min(xs)/1000:9.2f} us  cpu-med "
              f"{statistics.median(xs)/1000:9.2f} us", flush=True)


if __name__ == "__main__":
    main()
