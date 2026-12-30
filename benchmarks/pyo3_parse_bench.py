"""The parse call on the compiled PyO3 binding vs the ctypes path.

Issue parsanol-py#177 / #169. One artifact, one input per lane; the
compiled leg runs `parsanol._native` (PyO3), the ctypes leg runs the
shipped ctypes binding (`_ffi._native = None`, the same code the
published 1.8.34/1.8.35 wheels ship). Legs run interleaved per round
(one batch per leg per round) so host drift hits both alike; the
comparator is calling-thread CPU time (`thread_time_ns`) per call, min
and median over the rounds — the engine runs the parse on its
per-thread parser worker, so the calling thread's cost is the binding,
the handoff and the shaped-tree conversion.

Lanes: 1k / 100k — the SOTA JSON artifact tests/fixtures/constrain_json.json
with the ~1 KB and ~110 KB JSON documents of benchmarks/parse_call_bench.py.

    python3 benchmarks/pyo3_parse_bench.py 1k --rounds 25 --iters 5
    python3 benchmarks/pyo3_parse_bench.py 100k --rounds 15 --iters 1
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
    hp = ctypes.c_void_p(handle)
    data = text.encode("utf-8")
    pointer = parse_prepared(hp, data)
    wire = ctypes.string_at(pointer).decode("utf-8")
    free(ctypes.c_void_p(pointer))
    tree = lite_loads(wire)
    tree_pickle = pickle.dumps(tree, protocol=4)

    def compiled_artifact_parse():
        return artifact.parse(text, "main")

    def ctypes_artifact_parse():
        return artifact.parse(text, "main")

    def compiled_parse_shaped():
        return _ffi.parse_shaped(grammar_json, text)

    def ctypes_parse_shaped():
        return _ffi.parse_shaped(grammar_json, text)

    def compiled_native_direct():
        return native.parse_shaped(grammar_json, text)

    def abi_call_free():
        p = parse_prepared(hp, data)
        free(ctypes.c_void_p(p))

    def pickle_loads_tree():
        return pickle.loads(tree_pickle)

    def lite_loads_wire():
        return lite_loads(wire)

    legs = [
        ("_native.parse_shaped (compiled call)", "compiled", compiled_native_direct),
        ("_ffi.parse_shaped (compiled)", "compiled", compiled_parse_shaped),
        ("_ffi.parse_shaped (ctypes)", "ctypes", ctypes_parse_shaped),
        ("artifact.parse (compiled) -- THE CELL", "compiled", compiled_artifact_parse),
        ("artifact.parse (ctypes) -- baseline", "ctypes", ctypes_artifact_parse),
        ("C ABI parse+free (worker handoff)", "ctypes", abi_call_free),
        ("pickle.loads(tree) -- object floor", "either", pickle_loads_tree),
        ("lite_loads(wire) -- the ctypes flatten", "either", lite_loads_wire),
    ]
    info = {"wire": len(wire), "pickled": len(tree_pickle), "input": len(text)}
    return legs, info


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
    legs, info = build(args.lane)
    native = _ffi._native
    print(
        f"# lane={args.lane} input={info['input']} wire={info['wire']} "
        f"pickled={info['pickled']} py={sys.version.split()[0]} "
        f"engine={_ffi.engine_version()} native={native.engine_version()}",
        flush=True,
    )
    print(
        "# " + subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()[-46:],
        flush=True,
    )
    for _, mode, fn in legs:
        _ffi._native = None if mode == "ctypes" else native
        fn()
    _ffi._native = native
    samples = {name: [] for name, _, _ in legs}
    for _ in range(args.rounds):
        for name, mode, fn in legs:
            _ffi._native = None if mode == "ctypes" else native
            samples[name].append(cpu_per_call(fn, args.iters))
        _ffi._native = native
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
