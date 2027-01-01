"""The constrained-decoding mask cell: compiled PyO3 session vs ctypes.

Mirrors the official `parsanol-rs/benchmarks/published/constrained_decode_bench.py`
parsanol cell (`bench_parsanol`): the same deterministic vocabulary
(256 single-byte tokens + json-inert fillers), the same document and
byte trajectory, the same `mask_open` / `mask_step` / `mask_free` calls
through a `NativeContext`, the same median-of-steps microseconds per
token. The compiled leg runs the PyO3 extension; the ctypes leg runs the
shipped ctypes binding (`_ffi._native = None`). Sessions alternate
order, and every session asserts the two bindings emit byte-identical
wires at every step.

    python3 benchmarks/pyo3_mask_bench.py --vocab-size 32768 --sessions 6
    python3 benchmarks/pyo3_mask_bench.py --vocab-size 131072 --sessions 6
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time

import parsanol
from parsanol import _ffi
from parsanol._ffi import mask_free, mask_open, mask_step

DOC = ('{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, '
       '"deep": [true, null]}, "beta": "text"}')


def build_vocab(size: int) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    fillers: list[str] = []
    while len(chars) + len(fillers) < size:
        fillers.append(f"zz{len(fillers):06d}")
    return [(i, tok) for i, tok in enumerate(chars + fillers)]


def trajectory_ids() -> list[int]:
    return [b for b in DOC.encode("utf-8")]


def run_session(artifact: str, entry: str, vocab: list[tuple[int, str]],
                steps: int, mode: str):
    """One open + masked walk in the official cell's shape."""
    native = _ffi._native
    if mode == "ctypes":
        _ffi._native = None
    try:
        context = parsanol.NativeContext()
        start = time.perf_counter_ns()
        handle = mask_open(artifact, entry, vocab, context=context)
        compile_us = (time.perf_counter_ns() - start) / 1e3
        mask_us: list[float] = []
        cpu_us: list[float] = []
        wires: list[bytes] = []
        trajectory = trajectory_ids()
        prefix = ""
        for i in range(min(steps, len(trajectory))):
            start = time.perf_counter_ns()
            out = mask_step(handle, prefix, context=context)
            mask_us.append((time.perf_counter_ns() - start) / 1e3)
            if out is None or len(out) == 0:
                raise SystemExit(f"{mode}: step {i} returned an empty mask wire")
            if sum(1 for b in out if b) == 0:
                raise SystemExit(f"{mode}: step {i} mask allows nothing")
            wires.append(bytes(out))
            prefix += chr(trajectory[i])
        # A second, untimed walk with the calling thread's CPU clock: the
        # wall median above is the official cell's comparator and includes
        # host preemption; this one separates the binding from the load.
        prefix = ""
        for i in range(min(steps, len(trajectory))):
            start = time.thread_time_ns()
            out = mask_step(handle, prefix, context=context)
            cpu_us.append((time.thread_time_ns() - start) / 1e3)
            prefix += chr(trajectory[i])
        mask_free(handle, context=context)
        context.close()
        return compile_us, mask_us, cpu_us, wires
    finally:
        _ffi._native = native


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default="tests/fixtures/constrain_json.json")
    parser.add_argument("--entry", default="main")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--sessions", type=int, default=6)
    args = parser.parse_args()
    if _ffi._native is None:
        raise SystemExit("the compiled binding is not built in this install")
    artifact = open(args.artifact, encoding="utf-8").read()
    vocab = build_vocab(args.vocab_size)
    print(
        f"# vocab={args.vocab_size} steps={args.steps} sessions={args.sessions} "
        f"py={sys.version.split()[0]} engine={_ffi.engine_version()} "
        f"native={_ffi._native.engine_version()}",
        flush=True,
    )
    print("# " + subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()[-46:],
          flush=True)
    results = {"compiled": [], "ctypes": []}
    cpus = {"compiled": [], "ctypes": []}
    compiles = {"compiled": [], "ctypes": []}
    for session in range(args.sessions):
        order = ("compiled", "ctypes") if session % 2 == 0 else ("ctypes", "compiled")
        session_wires = {}
        for mode in order:
            compile_us, mask_us, cpu_us, wires = run_session(
                artifact, args.entry, vocab, args.steps, mode)
            session_wires[mode] = wires
            compiles[mode].append(compile_us)
            results[mode].append(statistics.median(mask_us))
            cpus[mode].append(statistics.median(cpu_us))
        assert session_wires["compiled"] == session_wires["ctypes"], (
            f"session {session}: the compiled and ctypes wires differ")
    for mode in ("compiled", "ctypes"):
        runs = results[mode]
        cpu_runs = cpus[mode]
        print(
            f"  {mode:<9} wall sessions={[round(v, 2) for v in runs]} "
            f"median {statistics.median(runs):.2f} us/token  min {min(runs):.2f}",
            flush=True,
        )
        print(
            f"  {mode:<9} cpu  sessions={[round(v, 2) for v in cpu_runs]} "
            f"median {statistics.median(cpu_runs):.2f} us/token  min {min(cpu_runs):.2f}",
            flush=True,
        )
        print(
            f"  {mode:<9} compile median {statistics.median(compiles[mode]) / 1000:.1f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
