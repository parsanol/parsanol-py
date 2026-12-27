"""Wall, thread CPU and process CPU per parse call (batch means), 1k lane.

The engine hands the parse to a per-thread worker (`with_parser_stack`):
`thread_time_ns` excludes the worker's CPU and `process_time_ns` includes
every thread of the process, so `process - thread` per call is the
engine's worker-thread CPU (parse + shaped value + JSON serialization) and
`wall` carries the handoff's scheduling wait as well. On the receipt host
(load 150) the wall column is dominated by that wait — the thread column
is the stable comparator.
"""

from __future__ import annotations

import ctypes
import statistics
import subprocess
import sys
import time
from pathlib import Path

from parsanol import PargArtifact, _ffi
from parsanol._json_lite import loads as lite_loads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parse_call_bench as bench  # noqa: E402

FIX = HERE.parent / "tests" / "fixtures" / "constrain_json.json"


def main():
    lane = sys.argv[1] if len(sys.argv) > 1 else "1k"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    text = bench.docs()[lane]

    art = PargArtifact(FIX.read_text(encoding="utf-8"))
    art.parse(text, "main")
    grammar_json = art._grammar_json("main")
    handle = _ffi._grammar_handles[grammar_json]
    lib = _ffi.load()
    pp = lib.parsanol_parg_parse_prepared
    free = lib.parsanol_parg_free
    hp = ctypes.c_void_p(handle)
    data = text.encode("utf-8")
    p0 = pp(hp, data)
    wire = ctypes.string_at(p0).decode("utf-8")
    free(ctypes.c_void_p(p0))

    def abi_call():
        p = pp(hp, data)
        free(ctypes.c_void_p(p))

    def loads_wire():
        return lite_loads(wire)

    def cell():
        return art.parse(text, "main")

    legs = [("C ABI call+free", abi_call), ("lite_loads(wire)", loads_wire),
            ("artifact.parse", cell)]
    print(f"# lane={lane} rounds={rounds} iters={iters} input={len(text)} wire={len(wire)}",
          flush=True)
    print("# " + subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()[-46:],
          flush=True)
    for _, fn in legs:
        fn()
    pc, tt, pt = time.perf_counter_ns, time.thread_time_ns, time.process_time_ns
    res = {n: {"wall": [], "thread": [], "proc": []} for n, _ in legs}
    for _ in range(rounds):
        for n, fn in legs:
            w0, c0, p0_ = pc(), tt(), pt()
            for _ in range(iters):
                fn()
            w1, c1, p1 = pc(), tt(), pt()
            res[n]["wall"].append((w1 - w0) / iters)
            res[n]["thread"].append((c1 - c0) / iters)
            res[n]["proc"].append((p1 - p0_) / iters)
    for n, _ in legs:
        w, c, p = res[n]["wall"], res[n]["thread"], res[n]["proc"]
        print(f"  {n:<20} wall-min {min(w)/1000:8.1f} med {statistics.median(w)/1000:8.1f} | "
              f"thread-min {min(c)/1000:7.2f} med {statistics.median(c)/1000:7.2f} | "
              f"proc-min {min(p)/1000:7.2f} med {statistics.median(p)/1000:7.2f} us", flush=True)


if __name__ == "__main__":
    main()
