"""The Python parse call's per-call cost: the cell, its decomposition, the floors.

Issue parsanol-py#169 (Refs parsanol-rs#1079). Every leg drives the SAME
loaded libparsanol, the SAME prepared-grammar handle and the SAME input,
so the legs are directly comparable. Legs run interleaved (one batch per
leg per round) so host drift hits all of them alike; the comparator is
CPU time per call (thread_time_ns), min and median over the rounds.
thread_time_ns counts the CALLING thread only: the engine runs its parse
on a per-thread worker (`with_parser_stack`), so the C-ABI call leg
measures the handoff and the engine's worker CPU is not in it — see
`parse_call_wall.py` for wall latency and process time beside it.

Lanes: 1k / 100k — the SOTA JSON artifact tests/fixtures/constrain_json.json
with a ~1 KB and a ~100 KB JSON document.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pickle
import statistics
import subprocess
import sys
import time
from array import array
from pathlib import Path

from parsanol import PargArtifact, _ffi
from parsanol._json_lite import loads as lite_loads

FIX = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "constrain_json.json"


def docs():
    doc1k = json.dumps({"key": 1, "value": [10, 20, 30, 40, 50],
                        "alpha": {"id": 7, "deep": [True, None, "text"], "name": "alpha-name"},
                        "beta": "some text here", "gamma": [{"a": 1}, {"b": 2}],
                        "delta": {"x": [1, 2, 3, 4, 5, 6, 7, 8], "y": "abcdefghij"}})
    while len(doc1k) < 1024:
        doc1k = doc1k[:-1] + ', "pad": "' + "z" * (1024 - len(doc1k) - 12) + '"}'
    items = [{"id": i, "name": f"item-{i:04d}", "tags": ["a", "b", "c"],
              "active": (i % 2 == 0), "score": round(i * 1.5, 2)}
             for i in range(1200)]
    return {"1k": doc1k, "100k": json.dumps(items)}


def flat_decode(cells, n):
    """A minimal pure-Python decode of the flat-u64 wire: less work than
    the real decoder (no string reassembly, no hash key strings), so a
    FLOOR for any pure-Python batch decoder."""
    out = []
    stack = [out]
    i = 0
    while i < n:
        tag = cells[i]
        i += 1
        if tag == 5 or tag == 7:
            new = []
            stack[-1].append(new)
            stack.append(new)
        elif tag == 6 or tag == 8:
            stack.pop()
        elif tag == 4:
            stack[-1].append(cells[i])
            i += 2
        elif tag == 1 or tag == 2 or tag == 3:
            stack[-1].append(cells[i])
            i += 1
        elif tag == 9 or tag == 10 or tag == 11:
            length = cells[i]
            i += 1 + (length + 7) // 8
            stack[-1].append(length)
        else:  # TAG_NIL
            stack[-1].append(None)
    return out


def build(lane, packed):
    text = docs()[lane]
    raw = FIX.read_text(encoding="utf-8")
    art = PargArtifact.from_bytes(PargArtifact.pack(raw)) if packed else PargArtifact(raw)
    art.parse(text, "main")  # warm: the handle is prepared here
    grammar_json = art._grammar_json("main")
    handle = _ffi._grammar_handles[grammar_json]
    lib = _ffi.load()
    parse_prepared = lib.parsanol_parg_parse_prepared
    free = lib.parsanol_parg_free
    hp = ctypes.c_void_p(handle)
    data = text.encode("utf-8")
    p0 = parse_prepared(hp, data)
    wire_str = ctypes.string_at(p0).decode("utf-8")
    free(ctypes.c_void_p(p0))
    tree = lite_loads(wire_str)
    pickled = pickle.dumps(tree, protocol=4)
    static_buf = ctypes.create_string_buffer(wire_str.encode("utf-8"))
    static_addr = ctypes.addressof(static_buf)

    # the flat-u64 batch ABI (parsanol_c_register / parsanol_c_parse_len)
    reg = lib.parsanol_c_register
    reg.argtypes = [ctypes.c_char_p]
    reg.restype = ctypes.c_uint64
    parse_len = lib.parsanol_c_parse_len
    parse_len.argtypes = [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t,
                          ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    parse_len.restype = ctypes.c_ssize_t
    flat_handle = reg(grammar_json.encode("utf-8"))
    flat_cap = 1 << 22
    flat_buf = (ctypes.c_uint64 * flat_cap)()
    n_cells = parse_len(flat_handle, data, len(data), flat_buf, flat_cap)
    cells = list(flat_buf[:n_cells]) if n_cells > 0 else []
    flat_addr = ctypes.addressof(flat_buf)
    wire_bytes = ctypes.string_at(flat_addr, n_cells * 8)

    def noop():
        return None

    def encode():
        return text.encode("utf-8")

    def string_at():
        return ctypes.string_at(static_addr)

    def loads_wire():
        return lite_loads(wire_str)

    def json_loads_wire():
        return json.loads(wire_str)

    def pickle_loads_tree():
        return pickle.loads(pickled)

    def abi_call_free():
        p = parse_prepared(hp, data)
        free(ctypes.c_void_p(p))

    def abi_call_read_free():
        p = parse_prepared(hp, data)
        s = ctypes.string_at(p)
        free(ctypes.c_void_p(p))
        return s

    def abi_call_read_decode_replace():
        p = parse_prepared(hp, data)
        s = ctypes.string_at(p).decode("utf-8", errors="replace")
        free(ctypes.c_void_p(p))
        return s

    def abi_call_read_decode_strict():
        p = parse_prepared(hp, data)
        s = ctypes.string_at(p).decode("utf-8")
        free(ctypes.c_void_p(p))
        return s

    def floor_i():
        p = parse_prepared(hp, data)
        s = ctypes.string_at(p).decode("utf-8")
        free(ctypes.c_void_p(p))
        return lite_loads(s)

    def runtime_parse_shaped_prepared():
        return _ffi.parse_shaped_prepared(handle, text)

    def runtime_parse_shaped():
        return _ffi.parse_shaped(grammar_json, text)

    def runtime_artifact_parse():
        return art.parse(text, "main")

    def flat_call():
        return parse_len(flat_handle, data, len(data), flat_buf, flat_cap)

    def flat_call_copy():
        n = parse_len(flat_handle, data, len(data), flat_buf, flat_cap)
        return ctypes.string_at(flat_addr, n * 8)

    def flat_copy_only():
        return ctypes.string_at(flat_addr, n_cells * 8)

    def flat_array_only():
        return array("Q", wire_bytes)

    def flat_touch():
        return [cells[i] for i in range(n_cells)]

    def flat_decode_python():
        return flat_decode(cells, n_cells)

    return [
        ("noop", noop),
        ("encode input (str->utf-8)", encode),
        ("ctypes.string_at(ptr) [wire bytes]", string_at),
        ("lite_loads(wire_str)  -- the flatten", loads_wire),
        ("json.loads(wire_str)", json_loads_wire),
        ("pickle.loads(tree)    -- binary-wire floor", pickle_loads_tree),
        ("C ABI call + free     -- engine work", abi_call_free),
        ("C ABI call + read + free", abi_call_read_free),
        ("C ABI call + read + decode(replace) + free", abi_call_read_decode_replace),
        ("C ABI call + read + decode(strict) + free", abi_call_read_decode_strict),
        ("lever (i) floor: prebound call+read+decode+loads", floor_i),
        ("_ffi.parse_shaped_prepared (the runtime call)", runtime_parse_shaped_prepared),
        ("_ffi.parse_shaped", runtime_parse_shaped),
        ("artifact.parse  -- THE CELL", runtime_artifact_parse),
        ("flat-u64 C ABI call (raw AST wire)", flat_call),
        ("flat-u64 call + wire copy to bytes", flat_call_copy),
        ("flat wire copy to bytes only", flat_copy_only),
        ("flat wire bytes -> array('Q')", flat_array_only),
        ("flat wire: touch every cell (python)", flat_touch),
        ("flat wire: minimal python decode", flat_decode_python),
    ], {"wire": len(wire_str), "cells": n_cells, "input": len(text),
        "pickled": len(pickled)}


def cpu_per_call(fn, iters):
    tt = time.thread_time_ns
    t0 = tt()
    for _ in range(iters):
        fn()
    return (tt() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=("1k", "100k"))
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    legs, info = build(args.lane, args.packed)
    print(f"# lane={args.lane} packed={args.packed} input={info['input']} "
          f"wire={info['wire']} chars flat_cells={info['cells']} "
          f"pickled={info['pickled']} py={sys.version.split()[0]}", flush=True)
    print("# " + subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()[-46:],
          flush=True)
    for _, fn in legs:
        fn()  # warm
    samples = {name: [] for name, _ in legs}
    for _ in range(args.rounds):
        for name, fn in legs:
            samples[name].append(cpu_per_call(fn, args.iters))
    print(f"# rounds={args.rounds} iters={args.iters} (interleaved)", flush=True)
    for name, _ in legs:
        xs = samples[name]
        print(f"  {name:<52} cpu-min {min(xs)/1000:9.2f} us  cpu-med "
              f"{statistics.median(xs)/1000:9.2f} us", flush=True)


if __name__ == "__main__":
    main()
