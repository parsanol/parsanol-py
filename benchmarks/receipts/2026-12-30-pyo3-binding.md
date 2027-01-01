# The compiled PyO3 binding: parse and mask — receipt (2026-12-30)

Issue `parsanol/parsanol-py#177` (owner decision: PyO3, not cffi/ctypes),
against the acceptance of #169 (parse call: Python-side ≤ 15 µs, fixed
cost ≤ ~20 µs total at 1 KB, and the 100 KB lane) and the mask-step lane
(`Refs parsanol-rs#1079, parsanol-py#162`).

Runtime: the `feat/pyo3-binding` tree at engine 1.8.35
(`parsanol-rs-version.txt` = `dc2134236a792520496e8f29a5ff24d8ec0438ed`).
The vendored cdylib (`libparsanol.dylib`) and the PyO3 extension
(`parsanol/_native.abi3.so`, PyO3 0.30.1, abi3-py39) are both built from
that engine tree by `scripts/vendor_engine.sh`. CPython 3.10.5 (venv).

Host: shared macOS 23.1.0, Apple M1 Max (10 cores), 91 users. The host
load averaged **33–150** over the session and every table carries the
`uptime` line its harness printed; the parse comparator is calling-thread
CPU (`thread_time_ns`, the engine parse runs on the per-thread worker so
the calling thread's time is the binding, the handoff and the
shaped-tree conversion — as in the 2026-12-30 floor receipt), and the
mask tables report both the official cell's wall `perf_counter_ns`
median and a calling-thread CPU walk (host preemption inflates wall).

## The parse cell — 1 KB and 100 KB

`benchmarks/pyo3_parse_bench.py` — interleaved legs, one batch per leg
per round, `thread_time_ns` per call. The ctypes legs run the shipped
ctypes binding (`_ffi._native = None`); the compiled legs run
`parsanol._native`.

### 1k lane (25 rounds, 5 iters; load 48.71 70.48 102.20; µs/call)

| leg | cpu-min | cpu-med |
|---|---:|---:|
| `_native.parse_shaped` (compiled call) | 16.78 | 22.37 |
| `_ffi.parse_shaped` (compiled) | 16.54 | 25.46 |
| `_ffi.parse_shaped` (ctypes) | 30.88 | 44.66 |
| **`artifact.parse` (compiled) — THE CELL** | **18.36** | **23.60** |
| `artifact.parse` (ctypes) — baseline | 30.02 | 36.66 |
| C ABI parse+free (worker handoff) | 3.96 | 10.44 |
| `pickle.loads(tree)` — object floor | 8.28 | 9.88 |
| `lite_loads(wire)` — the ctypes flatten | 20.75 | 21.92 |

### 100k lane (15 rounds, 1 iter; load 46.39 68.88 101.07)

| leg | cpu-min | cpu-med |
|---|---:|---:|
| `_native.parse_shaped` (compiled call) | 6.20 ms | 6.73 ms |
| `_ffi.parse_shaped` (compiled) | 5.94 ms | 6.85 ms |
| `_ffi.parse_shaped` (ctypes) | 9.45 ms | 9.87 ms |
| **`artifact.parse` (compiled) — THE CELL** | **6.05 ms** | **6.80 ms** |
| `artifact.parse` (ctypes) — baseline | 9.52 ms | 9.86 ms |
| C ABI parse+free (worker handoff) | 144.3 µs | 171.8 µs |
| `pickle.loads(tree)` — object floor | 4.32 ms | 4.58 ms |
| `lite_loads(wire)` — the ctypes flatten | 8.81 ms | 9.46 ms |

Reading:

- **1k**: the cell is **18.36 µs** min vs the ctypes baseline's 30.02 µs
  (1.63×; medians 23.60 vs 36.66 = 1.55× under load 49). The Python-side
  overhead is **cell − handoff = 18.36 − 3.96 = 14.4 µs** at min (13.2 µs
  at the medians), within the ≤ 15 µs acceptance; the fixed total is
  18.4 µs min (≤ ~20 µs). The object-construction floor is `pickle.loads`
  of the same tree at 8.28 µs; the binding's wire scan + key interning +
  number parse + dict build add ~6 µs over that floor (conversion only,
  measured in the same session with a converted wire, is ~14 µs).
- **100k**: the cell is **6.05 ms** min vs the baseline's 9.52 ms (1.57×;
  medians 6.80 vs 9.86 ms = 1.45×). Python-side is 5.91 ms vs 9.38 ms;
  the `pickle.loads` object floor is 4.32 ms (71 % of the cell) and the
  old `_json_lite` flatten is 8.81 ms — the Rust JSON→Python pass is
  ~1.5× the old flatten, and the remaining distance to the floor is the
  scan itself (1.06 MB of JSON syntax).
- The handoff floor (C ABI `parsanol_parg_parse_prepared` + free, calling
  thread) is 3.96 µs at 1k (3.63 µs for an empty `[]` input, so ~2.9 µs
  is the engine's own 1k parse work) and 144 µs at 100k.
- **What remains below ~18 µs at 1 KB is engine-side**: a binary
  shaped-tree wire (no JSON scan/parse — floor ≈ pickle 8.3 µs + handoff
  4.0 µs ≈ 12 µs total) or an in-thread parse door (the worker dispatch
  + wake is ~1–3 µs of the handoff). Both are `parsanol-rs` changes; the
  binding already meets the #169 acceptance over the existing JSON-text
  ABI.

## The mask cell — 32k and 128k

`benchmarks/pyo3_mask_bench.py` mirrors the official
`parsanol-rs/benchmarks/published/constrained_decode_bench.py` parsanol cell:
the same `DOC`, the same deterministic vocabulary (256 single-byte
tokens + `zz%06d` fillers), 28 steps, `NativeContext()`,
`mask_open`/`mask_step`/`mask_free`, median-of-steps µs/token. Sessions
alternate compiled and ctypes; every session asserts the two bindings
emit **byte-identical wires at every step**. A second, untimed walk
records the calling-thread CPU per step (the official wall median
includes host preemption).

### 32k vocabulary (6 sessions; load 33.54 45.16 79.07)

| binding | wall median | wall min | cpu median | cpu min |
|---|---:|---:|---:|---:|
| **compiled (`MaskSession`)** | **1.81** | 1.71 | **1.45** | 1.42 |
| ctypes (cdylib handle) | 3.33 | 2.94 | 2.48 | 2.40 |

compile (open) median: 69.5 ms compiled vs 83.9 ms ctypes.

### 128k vocabulary (6 sessions; load 34.24 44.76 78.33)

| binding | wall median | wall min | cpu median | cpu min |
|---|---:|---:|---:|---:|
| **compiled (`MaskSession`)** | **2.91** | 2.31 | **1.88** | 1.81 |
| ctypes (cdylib handle) | 8.83 | 3.96 | 2.97 | 2.92 |

compile (open) median: 441.7 ms compiled vs 431.2 ms ctypes. The wall
sessions on this loaded host were `[16.19, 2.31, 2.35, 6.17, 3.33, 2.48]`
(compiled) and `[18.21, 4.77, 12.98, 7.88, 9.79, 3.96]` (ctypes): a
single preemption inside a 28-step walk moves a session's median, which
is why the CPU walk is reported beside the official comparator. A
separate probe at load 29 measured the official call pattern at 1.21 µs
wall / 1.30 µs CPU at 32k and 1.50 µs wall / 1.58 µs CPU at 128k (and
`handle.step` directly at 1.08 / 1.47 µs wall — the `_ffi.mask_step`
wrapper is ~0.1 µs).

### The official harness

`parsanol-rs/benchmarks/published/constrained_decode_bench.py` (default
`json-artifact.json`, per-engine subprocess with RSS isolation).

| vocab | binding | mask µs/token | compile | peak RSS |
|---|---|---:|---:|---:|
| 32768 | compiled | **1.58** | 101.7 ms | 54.5 MB |
| 32768 | ctypes baseline | 2.75 | 165.0 ms | 50.3 MB |
| 131072 | compiled | **2.25** | 254.3 ms | 141.0 MB |
| 131072 | ctypes baseline | 5.46 | 188.7 ms | 143.0 MB |

Targets ≤ 2 µs/token at 32k and ≤ 3 µs/token at 128k: **met** (1.58 /
2.25 µs/token in the official harness; 1.81 / 2.91 µs/token wall medians
in the A/B harness; 1.45 / 1.88 µs/token CPU medians). xgrammar and
llguidance are not installed on this host, so those two engine rows fail
to import (unrelated to parsanol).

Note: the official parsanol cell does not assert that the trajectory byte
is allowed at each step (only that the wire is non-empty and allows
something — the engine's mask under-approximates); the A/B harness
mirrors those assertions plus the byte-identical wire equality.

## Tests

- Compiled binding + vendored cdylib: `pytest tests -q` → **191 passed,
  6 skipped** (baseline 170 passed, 6 skipped + the 21 new tests in
  `tests/test_pyo3_binding.py`). The 6 skips are the pre-existing
  environment-gated ones (torch, explicit-policy/old native libraries).
- Extension removed (ctypes fallback): **172 passed, 25 skipped** — the
  extension-requiring tests skip, the rest of the suite is green.
- `_native` imports on CPython 3.9.25, 3.10.5, 3.12.11 and 3.13.6 (abi3).
- Parity pinned in `tests/test_pyo3_binding.py`: embedded fixture accept/
  reject cases, value forms (numbers, escapes, unicode, deep nesting),
  grammar and envelope inputs with failure wires, packed artifact parse,
  mask wire per step at 2048/32768 vocab, mask errors, three-thread
  session, and the missing-extension fallback.

## Not changed

`requires-python` and dependencies are unchanged; the ctypes path stays
the fallback for an install without the extension (sdist/unsupported
platform), a library of another engine version, or an explicit
`NativeContext` pinned to its own library. The wheel matrix retags every
wheel `cp39-abi3-<platform>` (`scripts/retag_wheel.py`) — the wheel
build was not run in CI from this worktree.

## Reproduce

```sh
# the extension from the pinned engine tree (also built inside each wheel leg)
bash scripts/vendor_engine.sh
# or locally, against an already fetched tmp/engine:
cargo build --manifest-path ext/parsanol_native/Cargo.toml --release
cp ext/parsanol_native/target/release/libparsanol_native.dylib src/parsanol/_native.abi3.so

export PARSANOL_CDYLIB=$PWD/src/parsanol/lib/libparsanol.dylib
PYTHONPATH=src python -m pytest tests -q

PYTHONPATH=src python benchmarks/pyo3_parse_bench.py 1k  --rounds 25 --iters 5
PYTHONPATH=src python benchmarks/pyo3_parse_bench.py 100k --rounds 15 --iters 1
PYTHONPATH=src python benchmarks/pyo3_mask_bench.py --vocab-size 32768  --sessions 6
PYTHONPATH=src python benchmarks/pyo3_mask_bench.py --vocab-size 131072 --sessions 6

# the official mask harness (parsanol-rs checkout)
PYTHONPATH=src python ../parsanol-rs/benchmarks/published/constrained_decode_bench.py \
  --vocab-size 32768 --steps 28
PYTHONPATH=src python ../parsanol-rs/benchmarks/published/constrained_decode_bench.py \
  --vocab-size 131072 --steps 28
```
