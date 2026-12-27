# The parse call's per-call cost — receipt (2026-12-27)

Issue `parsanol/parsanol-py#169` (`Refs parsanol-rs#1079, parsanol-py#162`).
Runtime: `parsanol 1.8.26.x`, engine `parsanol-rs` `e1d49438be14` (1.8.26).
Baseline: the published **1.8.26.0** wheel (1.8.26.1 changed only
`mask_step`; the parse path is identical).

Host: shared macOS 23.1.0, Apple M1 Max (10 cores), CPython 3.10.5.
The host was under heavy load from other sessions throughout — the load
average is recorded beside every table (110–390; `uptime`). `thread_time_ns`
(calling thread) is the comparator; wall and process time are given where
they say something about the engine's per-thread worker.

## The cell

`PargArtifact.parse(text, "main")` against the SOTA JSON artifact
`tests/fixtures/constrain_json.json`:

| lane | input | shaped-tree wire |
|---|---|---|
| **1k** | 1,034-byte JSON document | 3,476 chars |
| **100k** | 110,349-byte JSON document | 1,061,094 chars |

The engine returns the shaped tree as JSON text through
`parsanol_parg_parse_prepared` (the prepared-grammar ABI, rs#851); the
runtime reads that wire and flattens it with the C JSON scanner
(`_json_lite.loads`).

## Baseline: the published 1.8.26.0 parse call

Thread CPU per call (`thread_time_ns`), batch of 15 calls, 30
interleaved rounds, load ~150: **45 µs** minimum at 1k (median 89 µs —
the spread is ±25 µs under this load). The earlier "~146 µs" figure does
not reproduce here: the 1.6.x cell was pubid-grammar's `iso.json`
artifact, `identifier` entry, input "ISO 1234", on a host at load 33.
Today that call measures 13 µs thread-CPU min on this host (its wire is
only 170 chars).

At 100k the cell is **9.89 ms** min (median 11.9 ms, load ~200).

## Decomposition

`benchmarks/parse_call_bench.py` — same library, same handle, same input;
legs interleaved per round. `thread_time_ns` counts the **calling thread
only**: the engine runs the parse on a per-thread worker
(`with_parser_stack`), so the `C ABI call` leg is the handoff and the
worker's CPU is not in this table (see "The worker handoff" below).

### 1k lane (load ~150; min / median, µs)

| leg | min | med |
|---|---:|---:|
| `encode` input (str → utf-8) | 0.25 | 0.32 |
| `ctypes.string_at(ptr)` (wire bytes) | 0.43 | 0.67 |
| **`lite_loads(wire)` — the flatten** | **21.26** | **21.90** |
| `json.loads(wire)` (stdlib comparison) | 21.29 | 22.06 |
| `pickle.loads(tree)` — binary-wire floor | 7.61 | 7.93 |
| `C ABI call + free` — the handoff | 11.65 | 32.26 |
| `C ABI call + read + free` | 12.47 | 29.64 |
| `C ABI call + read + decode(replace) + free` | 14.59 | 31.11 |
| lever (i) floor: prebound call+read+decode+loads | 42.96 | 71.93 |
| `_ffi.parse_shaped_prepared` (the runtime call) | 52.64 | 82.09 |
| `_ffi.parse_shaped` | 57.15 | 78.59 |
| **`artifact.parse` — THE CELL** | **45.26** | **88.83** |
| flat-u64 C ABI call (`parsanol_c_parse_len`) | 144.77 | 206.34 |
| flat-u64 call + wire copy to bytes | 134.75 | 179.70 |
| **flat wire: touch every cell (Python)** | **24.66** | 25.47 |
| **flat wire: minimal Python decode** | **87.59** | 90.61 |

Reading: the flatten is 21 µs of the 45 µs cell (47 %); the calling
thread's C-ABI handoff 12 µs; the wire read + UTF-8 decode < 1 µs; the
ctypes marshal + encode < 1 µs; the remaining ~10 µs is allocator/GC work
of building the same ~hundreds of Python objects.

### 100k lane (load ~200; min / median)

| leg | min | med |
|---|---:|---:|
| **`lite_loads(wire)` — the flatten** | **9.15 ms** | **11.23 ms** |
| `json.loads(wire)` | 9.15 ms | 12.17 ms |
| `pickle.loads(tree)` — binary-wire floor | 4.15 ms | 5.25 ms |
| `C ABI call + free` — the handoff | 133 µs | 177 µs |
| `C ABI call + read + free` (1.06 MB wire copied) | 269 µs | 417 µs |
| `+ decode` (1.06 MB UTF-8 → str) | 361 µs | 512 µs |
| lever (i) floor | 9.88 ms | 12.67 ms |
| **`artifact.parse` — THE CELL** | **9.89 ms** | **11.91 ms** |
| flat-u64 C ABI call | 44.19 ms | 53.55 ms |
| flat wire: touch every cell (Python) | 8.63 ms | 9.05 ms |
| flat wire: minimal Python decode | 33.41 ms | 40.59 ms |

At 100k the flatten is **92 %** of the call; the engine handoff 1.3 %; the
1 MB wire copy + decode 2.3 %.

## The worker handoff (1k, load ~147)

`benchmarks/parse_call_wall.py` — wall, thread CPU, and process CPU per
call (process − thread = the engine worker thread's CPU: parse + shaped
value + JSON serialization):

| leg | wall min | thread min | process min |
|---|---:|---:|---:|
| `C ABI call + free` | 437 µs | 13.3 µs | 281 µs |
| `lite_loads(wire)` | 22.8 µs | 22.8 µs | 22.8 µs |
| `artifact.parse` | 552 µs | 57.7 µs | 373 µs |

On this loaded host the engine worker's CPU (≈ 270–315 µs) and the
handoff's scheduling wait dominate wall time; the Python-side work is the
~23 µs flatten + ~13 µs calling-thread handoff. (The worker's CPU is
contention-inflated here; the issue's ~20–30 µs engine estimate is for a
quiet host.) The worker thread is engine-side (`with_parser_stack`,
parsanol-rs) — not this runtime's to move.

## Floors, computed with the measurements

### (i) The Python-side diet — the per-handle parser

`parse_shaped_prepared` used to rebuild its call setup every call:
`context.load()`, `ctypes.c_void_p(handle)`, two CDLL attribute lookups,
and `_take_owned`'s second `load()` and its own `c_void_p` for the free.
One parser per `(library, handle)` now builds the typed
`parsanol_parg_parse_prepared`, the handle cell and the typed free once
(mirroring the mask stepper of py#162 / PR #170). What the diet removes
is ~7 operations per call. In a paired in-process A/B (published body vs
the parser, 80 rounds, load ~190) the min is 37.56 vs 37.32 µs and the
paired old−new median is −1.0 µs (new faster in 38/80 rounds) — **no
resolvable difference on this host**; structurally it is the ~1 µs the
hoisted operations cost.

**Floor of (i) = the prebound leg** (every per-call setup hoisted, the
input re-encoded per call as it must be): 42.96 µs in the 1k table above
(vs 45.26 for the cell), 32.9 µs in the lower-load paired run (vs
37.6 µs) — the encode, the call, the read, the decode and the 21 µs
flatten remain. The target (Python-side ≤ 15 µs) is **not reachable** by
any Python-side diet: the flatten alone is 21 µs (1k) and 9.15 ms
(100k).

### (ii) A batch decoder over the flat-u64 wire

The C ABI already carries a flat-u64 batch encoding
(`parsanol_c_register` + `parsanol_c_parse_len`, used by the Ruby ffi
tier's BatchDecoder) — but it emits the **raw AST**, not the shaped tree,
and it is far slower to produce:

- the engine's batch entry alone: **145 µs** at 1k (12× the prepared
  shaped-tree ABI's 11.7 µs) and **44 ms** at 100k;
- 1,159 u64 cells at 1k (400,827 at 100k): **just touching every cell in
  Python costs 24.7 µs** (8.6 ms at 100k), and a minimal pure-Python
  decode 87.6 µs (33.4 ms) — before any string reassembly, hash keys or
  the raw-AST transformation the shaped tree requires.

**Floor of (ii) = 6× today's whole call. Dead** — the C JSON scanner
(21 µs) is already the batch decoder.

### (iii) A compiled binding

Measured with a hand-written `METH_FASTCALL` CPython extension
(`benchmarks/floor_iii_cext.c`, `benchmarks/parse_call_floor_iii.py`,
load ~110, 1k):

| call mechanism | min µs | med µs |
|---|---:|---:|
| ctypes prebound `call + free` | 9.13 | 21.95 |
| cext `call_null` (mechanism floor, NULL handle) | 0.82 | 1.40 |
| cext `call_len` (call + strlen + free, no objects) | 5.43 | 18.00 |
| cext `shape_str` (call + `PyUnicode_DecodeUTF8` + free) | 6.33 | 19.41 |
| cext `shape_loaded` (+ `_json_lite.loads`) | 35.67 | 61.20 |
| ctypes prebound call+read+decode+loads (lever i floor) | 38.60 | 72.46 |
| **`pickle.loads(tree)` — binary-wire object floor** | **9.72** | **10.51** |

- **Over the existing JSON-text ABI** a compiled binding removes only the
  ctypes marshalling and the intermediate bytes: 38.6 → 35.7 µs (~3 µs,
  7 %). Its floor is ~35 µs — the target is still not reachable.
- **With a binary shaped-tree wire** the object-construction floor is
  `pickle.loads` of the same tree: **7.6–9.7 µs** at 1k (4.15 ms at
  100k). Plus the call (~1 µs) that is **~10 µs Python-side ≤ 15 µs**,
  and total ≈ engine (~5–13 µs thread-CPU) + ~10 µs ≈ **15–23 µs** —
  the only lever that reaches the target.

**What a compiled binding needs:** (a) an engine C ABI entry that returns
the shaped tree as a binary wire (or a PyO3 extension that links the
engine crate directly); (b) an interpreter-aware (abi3) extension built
in `wheels.yml` — today the matrix builds pure-Python wheels around a
cross-compiled cdylib and retags `py3-none-any`; and (c) the pure-Python
path kept as the fallback. All three are owner decisions (new ABI,
dependencies, wheel pipeline) — not attempted here.

### (iv) Nothing

Today's cell: 45 µs at 1k, 9.89 ms at 100k.

## What landed

The Python-side diet (i): one parser per `(library, handle)` in
`src/parsanol/_ffi.py` (`_PARSE_PARSERS`, `_shape_parser`, `_loaded_lib`),
used by `parse_shaped_prepared` and `parse_shaped`. No public API change:
same signatures, same return shapes, same None-on-rejection, the free
still runs when the wire read raises, a library without the prepared ABI
keeps the un-hoisted path. `tests/test_parse_call_diet.py` pins the
result to the published call body and the one-shot grammar-wire entry
across accepted and rejected inputs, through the JSON artifact, the
packed artifact, and a `NativeContext`; the parser is built once per
handle; a read failure still frees; the untyped-export fallback holds.

Interleaved A/B against the published 1.8.26.0 wheel (same interpreter,
same libparsanol, 6 rounds alternating, load ~150): baseline
min 53.2 / median 84.7 µs vs candidate min 56.1 / median 75.6 µs; paired
median 6.5 µs, candidate faster in 4/6 rounds — **not resolvable above
the ±25 µs run-to-run spread**. The diet's structural saving is the ~1 µs
above; at 100k it touches ~1 µs of a 9.9 ms cell, i.e. nothing
measurable there either.

## Acceptance

**Not met by Python-side levers**: Python-side overhead is ~25–35 µs at
1k (flatten 21 µs + wire read/decode ~1 µs + binding/allocator ~10 µs)
and ~9.5 ms at 100k (flatten 9.15 ms). The compile-time floor that can
meet ≤ 15 µs is lever (iii) with a binary shaped-tree wire — measured at
~10 µs Python-side — and is left to the owner (new engine ABI + compiled
extension in the wheel matrix, or PyO3).

## Reproduce

```sh
pip install parsanol==1.8.26.0 pytest                     # baseline wheel
python benchmarks/parse_call_bench.py 1k  --rounds 30 --iters 15
python benchmarks/parse_call_bench.py 100k --rounds 25 --iters 1
python benchmarks/parse_call_wall.py 1k 40 10
python benchmarks/parse_call_floor_iii.py 1k 50 5         # builds the cext via cc
```
