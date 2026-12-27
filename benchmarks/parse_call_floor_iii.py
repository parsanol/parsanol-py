"""Lever (iii) floor: the same parse call through ctypes (prebound) and a
hand-written METH_FASTCALL extension; plus the binary-wire object floor.

`floor_iii_cext.c` is a measurement harness only — it is not built by the
wheel and not part of the package. The script compiles it beside itself
on first use (`cc -shared -fPIC -O2 -undefined dynamic_lookup` on macOS,
`cc -shared -fPIC` elsewhere).

Legs (interleaved per round, thread_time_ns per call):
  ctypes prebound call+free              the binding's call floor
  cext   call_null                       the call mechanism floor alone
  cext   call_len (call+strlen+free)     the engine call, no Python object
  cext   shape_str (call+str+free)       a compiled binding over the JSON-text ABI
  cext   shape_loaded (+ json decode)    ... complete over the JSON-text ABI
  ctypes prebound call+read+decode+loads lever (i)'s floor
  pickle.loads(tree)                     a C decoder building the same objects
                                         from a binary wire (the only way under
                                         the 15 us Python-side target)
"""

from __future__ import annotations

import ctypes
import pickle
import statistics
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

from parsanol import PargArtifact, _ffi
from parsanol._json_lite import loads as lite_loads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parse_call_bench as bench  # noqa: E402

FIX = HERE.parent / "tests" / "fixtures" / "constrain_json.json"
SOURCES = ("floor_iii_cext.c",)


def build_extension():
    """Compile `floor_iii_cext.c` beside this file if `_parsefast` is absent."""
    try:
        import _parsefast  # type: ignore[import-not-found]
        return _parsefast
    except ImportError:
        pass
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = HERE / f"_parsefast{suffix}"
    cmd = ["cc", "-shared", "-fPIC", "-O2"]
    if sys.platform == "darwin":
        cmd += ["-undefined", "dynamic_lookup"]
    include = sysconfig.get_paths().get("include")
    if include:
        cmd.append(f"-I{include}")
    cmd += ["-o", str(out), str(HERE / "floor_iii_cext.c")]
    subprocess.run(cmd, check=True)
    sys.path.insert(0, str(HERE))
    import _parsefast  # type: ignore[import-not-found]
    return _parsefast


def main():
    lane = sys.argv[1] if len(sys.argv) > 1 else "1k"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    parse_fast = build_extension()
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
    tree = lite_loads(wire)
    pickled = pickle.dumps(tree, protocol=4)

    parse_fast.bind(ctypes.cast(pp, ctypes.c_void_p).value,
                    ctypes.cast(free, ctypes.c_void_p).value, handle)
    parse_fast.bind_loads(lite_loads)

    def ctypes_call():
        p = pp(hp, data)
        free(ctypes.c_void_p(p))

    def ctypes_cell():
        p = pp(hp, data)
        s = ctypes.string_at(p).decode("utf-8")
        free(ctypes.c_void_p(p))
        return lite_loads(s)

    legs = [
        ("ctypes prebound call+free", ctypes_call),
        ("cext   call_null", lambda: parse_fast.call_null(data)),
        ("cext   call_len (call+strlen+free)", lambda: parse_fast.call_len(data)),
        ("cext   shape_str (call+str+free)", lambda: parse_fast.shape_str(data)),
        ("cext   shape_loaded (+ json decode)", lambda: parse_fast.shape_loaded(data)),
        ("ctypes prebound call+read+decode+loads", ctypes_cell),
        ("pickle.loads(tree) binary-wire floor", lambda: pickle.loads(pickled)),
    ]
    print(f"# lane={lane} rounds={rounds} iters={iters} py={sys.version.split()[0]}", flush=True)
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
        print(f"  {name:<44} cpu-min {min(xs)/1000:8.2f} us  cpu-med "
              f"{statistics.median(xs)/1000:8.2f} us", flush=True)


if __name__ == "__main__":
    main()
