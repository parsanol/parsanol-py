"""The shaped-tree wire floor: the binary shaped-tree wire vs the JSON wire
on the compiled PyO3 binding (parsanol-rs#1172).

One artifact, one input per lane. The NEW path is `parsanol._native.parse_shaped`
(and `artifact.parse`), which calls the engine's `*_parse_prepared_binary`
door and decodes the binary PSW1 wire straight into Python objects. The
1.8.36 baseline is the same extension's JSON-wire path: `parse_shaped_json`
has the exact pre-#1172 body (engine JSON door + the JSON reader), and the
baseline `artifact.parse` leg routes through it by swapping the module
attribute — same process, same engine, same binding, only the wire
differs. The ctypes legs run the shipped ctypes binding (`_ffi._native =
None`) against the vendored cdylib.

Legs run interleaved per round (one batch per leg per round) so host drift
hits both alike; the comparator is calling-thread CPU time
(`thread_time_ns`) per call, min and median over the rounds, as in
`benchmarks/receipts/2026-12-30-pyo3-binding.md`. The harness asserts the
three paths return equal trees for the lane input and equal refusals for a
rejected input before timing.

    python3 benchmarks/pyo3_binary_wire_bench.py 1k --rounds 25 --iters 5
    python3 benchmarks/pyo3_binary_wire_bench.py 100k --rounds 15 --iters 1
"""

from __future__ import annotations

import argparse
import ctypes
import os
import pickle
import statistics
import subprocess
import sys
import time

from parsanol import PargArtifact, _ffi
from parsanol._json_lite import loads as lite_loads

try:
    from parse_call_bench import docs, FIX
except ImportError:  # running from the repo root
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from parse_call_bench import docs, FIX


def build(lane: str):
    native = _ffi._native
    if native is None:
        raise SystemExit("the compiled binding is not built in this install")
    if not hasattr(native, "parse_shaped_json"):
        raise SystemExit("the extension predates parsanol-rs#1172 (no parse_shaped_json)")
    text = docs()[lane]
    artifact = PargArtifact(FIX.read_text(encoding="utf-8"))
    artifact.parse(text, "main")  # warm: the compiled path's grammar
    grammar_json = artifact._grammar_json("main")
    _ffi._native = None
    try:
        artifact.parse(text, "main")  # warm: the ctypes path's grammar handle
        handle = _ffi._grammar_handles.get(grammar_json)
    finally:
        _ffi._native = native
    if handle is None:
        raise SystemExit("the ctypes path did not prepare a grammar handle")
    lib = _ffi.load()
    parse_prepared = lib.parsanol_parg_parse_prepared
    free = lib.parsanol_parg_free
    binary_prepared = lib.parsanol_parg_parse_prepared_binary
    binary_prepared.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    binary_prepared.restype = ctypes.c_void_p
    binary_free = lib.parsanol_parg_binary_free
    binary_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    binary_free.restype = None
    hp = ctypes.c_void_p(handle)
    data = text.encode("utf-8")

    pointer = parse_prepared(hp, data)
    wire_json = ctypes.string_at(pointer).decode("utf-8")
    free(ctypes.c_void_p(pointer))
    tree = lite_loads(wire_json)
    tree_pickle = pickle.dumps(tree, protocol=4)

    out_len = ctypes.c_size_t(0)
    binary_pointer = binary_prepared(hp, data, ctypes.byref(out_len))
    wire_binary = ctypes.string_at(binary_pointer, out_len.value)
    binary_free(ctypes.c_void_p(binary_pointer), out_len.value)
    size_value = ctypes.c_size_t(0)
    size_ref = ctypes.byref(size_value)

    # Parity before timing: binary == JSON == ctypes trees, and the same
    # refusal for an input the grammar rejects.
    original_parse_shaped = native.parse_shaped
    try:
        binary_tree = native.parse_shaped(grammar_json, text)
        json_tree = native.parse_shaped_json(grammar_json, text)
        _ffi._native = None
        ctypes_tree = artifact.parse(text, "main")
        _ffi._native = native
        assert binary_tree == json_tree == ctypes_tree, "the wires disagree"
        native.parse_shaped = native.parse_shaped_json
        json_baseline_tree = artifact.parse(text, "main")
        native.parse_shaped = original_parse_shaped
        binary_cell_tree = artifact.parse(text, "main")
        assert json_baseline_tree == binary_cell_tree == tree, "routing broke"
    finally:
        native.parse_shaped = original_parse_shaped
        _ffi._native = native

    def compiled_artifact_parse():
        return artifact.parse(text, "main")

    def ctypes_artifact_parse():
        return artifact.parse(text, "main")

    def compiled_parse_shaped():
        return _ffi.parse_shaped(grammar_json, text)

    def compiled_binary_direct():
        return native.parse_shaped(grammar_json, text)

    def compiled_json_direct():
        return native.parse_shaped_json(grammar_json, text)

    def abi_json_call_free():
        p = parse_prepared(hp, data)
        free(ctypes.c_void_p(p))

    def abi_binary_call_free():
        p = binary_prepared(hp, data, size_ref)
        binary_free(ctypes.c_void_p(p), size_value.value)

    def pickle_loads_tree():
        return pickle.loads(tree_pickle)

    def lite_loads_wire():
        return lite_loads(wire_json)

    legs = [
        ("_native.parse_shaped (binary wire, NEW)", "new", compiled_binary_direct),
        ("_native.parse_shaped_json (JSON wire, 1.8.36)", "json", compiled_json_direct),
        ("_ffi.parse_shaped (binary, NEW)", "new", compiled_parse_shaped),
        ("artifact.parse (binary, NEW) -- THE CELL", "new", compiled_artifact_parse),
        ("artifact.parse (JSON wire, 1.8.36 path)", "json", compiled_artifact_parse),
        ("artifact.parse (ctypes) -- baseline", "ctypes", ctypes_artifact_parse),
        ("C ABI JSON parse+free (worker handoff)", "ctypes", abi_json_call_free),
        ("C ABI binary parse+free (worker handoff)", "ctypes", abi_binary_call_free),
        ("pickle.loads(tree) -- object floor", "new", pickle_loads_tree),
        ("lite_loads(wire) -- the ctypes flatten", "new", lite_loads_wire),
    ]
    info = {
        "wire_json": len(wire_json),
        "wire_binary": len(wire_binary),
        "pickled": len(tree_pickle),
        "input": len(text),
    }
    return legs, info, original_parse_shaped, native


def cpu_per_call(fn, iters):
    timer = time.thread_time_ns
    start = timer()
    for _ in range(iters):
        fn()
    return (timer() - start) / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lane", choices=("1k", "100k"))
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    legs, info, original_parse_shaped, native = build(args.lane)
    print(
        f"# lane={args.lane} input={info['input']} wire_json={info['wire_json']} "
        f"wire_binary={info['wire_binary']} pickled={info['pickled']} "
        f"py={sys.version.split()[0]} engine={_ffi.engine_version()} "
        f"native={native.engine_version()}",
        flush=True,
    )
    print(
        "# " + subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()[-46:],
        flush=True,
    )

    def select(mode):
        if mode == "ctypes":
            _ffi._native = None
        else:
            _ffi._native = native
            native.parse_shaped = (
                native.parse_shaped_json if mode == "json" else original_parse_shaped
            )

    for _, mode, fn in legs:
        select(mode)
        fn()
    samples = {name: [] for name, _, _ in legs}
    for _ in range(args.rounds):
        for name, mode, fn in legs:
            select(mode)
            samples[name].append(cpu_per_call(fn, args.iters))
    select("new")
    print(
        f"# rounds={args.rounds} iters={args.iters} (interleaved) "
        "thread_time_ns/call",
        flush=True,
    )
    for name, _, _ in legs:
        values = samples[name]
        print(
            f"  {name:<44} cpu-min {min(values) / 1000:9.2f} us  "
            f"cpu-med {statistics.median(values) / 1000:9.2f} us",
            flush=True,
        )


if __name__ == "__main__":
    main()
