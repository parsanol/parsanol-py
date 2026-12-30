# The parse call's per-call floor on 1.8.34 — receipt (2026-12-30)

Issue `parsanol/parsanol-py#169` — follow-up verification to the
2026-12-27 diet receipt (`2026-12-27-parse-call-diet.md`, PR #171)
(`Refs parsanol-rs#1079, parsanol-py#162`).

Runtime: the **published 1.8.34.0 wheel** (PyPI latest). The parse path
is identical to `origin/main` 1.8.35.0 — the two commits differ only in
`pyproject.toml` and `parsanol-rs-version.txt` (`diff 30ce173..cbb2e1f`
= 2 lines), and the 1.8.34 (`fb445c9`) and 1.8.35 (`dc21342`) engines
export the same C ABI, including the same JSON-text shaped-tree wire.

Host: shared macOS 23.1.0, Apple M1 Max (10 cores), CPython 3.10.5 —
**load averages 215–226 (91 users)** throughout. The host was far more
loaded than on 2026-12-27 (110–200), so medians are inflated; `cpu-min`
(calling thread) is the comparator, as in the prior receipt.

## Where #169 stands

PR #171 (`1.8.26.2`) landed lever (i): one parser per `(library,
handle)` (`_PARSE_PARSERS`, `_shape_parser`, `_loaded_lib`), so a call
is one ctypes call into `parsanol_parg_parse_prepared`, the wire's
read + UTF-8 decode + free, and the JSON flatten. The issue's 2026-12-27
comment states the pure-Python levers are exhausted and leaves the
compiled-binding decision (motive: a binary shaped-tree wire) to the
owner (#177). This round re-measured on the current wheel and probed
every remaining pure-Python decode lever: **none is materially below
today's number**.

## The cell (published 1.8.34.0)

`PargArtifact.parse(text, "main")` against `tests/fixtures/constrain_json.json`:

| lane | input | shaped-tree wire |
|---|---|---|
| **1k** | 1,034-byte JSON document | 3,476 chars |
| **100k** | 110,349-byte JSON document | 1,061,094 chars |

`benchmarks/parse_call_bench.py` — interleaved legs, `thread_time_ns`
per call (the calling thread only: the engine runs the parse on its
per-thread worker, so the worker's CPU is not in this table).

### 1k lane (25 rounds, 10 iters, load ~226; min / median, µs)

| leg | min | med |
|---|---:|---:|
| `encode` input (str → utf-8) | 0.22 | 0.33 |
| `ctypes.string_at(ptr)` (wire bytes) | 0.38 | 0.50 |
| **`lite_loads(wire)` — the flatten** | **20.65** | **21.36** |
| `json.loads(wire)` | 21.22 | 21.70 |
| `pickle.loads(tree)` — binary-wire floor | 7.96 | 8.20 |
| `C ABI call + free` — the worker handoff | 7.54 | 14.66 |
| `C ABI call + read + free` | 13.99 | 23.58 |
| `C ABI call + read + decode(strict) + free` | 5.42 | 21.68 |
| lever (i) floor: prebound call+read+decode+loads | 34.45 | 64.81 |
| `_ffi.parse_shaped_prepared` (the runtime call) | 39.48 | 65.62 |
| `_ffi.parse_shaped` | 37.19 | 61.83 |
| **`artifact.parse` — THE CELL** | **34.89** | **64.44** |
| flat-u64 C ABI call (`parsanol_c_parse_len`, raw AST) | 142.16 | 183.25 |
| **flat wire: touch every cell (Python)** | **24.85** | **25.27** |
| **flat wire: minimal Python decode** | **87.71** | **88.79** |

### 100k lane (20 rounds, 1 iter, load ~226; min / median)

| leg | min | med |
|---|---:|---:|
| `encode` input (str → utf-8) | 6.58 µs | 15.92 µs |
| `ctypes.string_at(ptr)` (wire bytes) | 11.46 µs | 12.96 µs |
| **`lite_loads(wire)` — the flatten** | **9.27 ms** | **11.11 ms** |
| `json.loads(wire)` | 9.28 ms | 12.13 ms |
| `pickle.loads(tree)` — binary-wire floor | 4.37 ms | 6.05 ms |
| `C ABI call + free` — the worker handoff | 126.9 µs | 164.5 µs |
| `C ABI call + read + free` | 240.2 µs | 346.1 µs |
| `C ABI call + read + decode(strict) + free` | 341.2 µs | 498.1 µs |
| lever (i) floor | 9.60 ms | 10.89 ms |
| `_ffi.parse_shaped_prepared` | 10.00 ms | 11.10 ms |
| `_ffi.parse_shaped` | 9.80 ms | 11.05 ms |
| **`artifact.parse` — THE CELL** | **9.64 ms** | **10.37 ms** |
| flat-u64 C ABI call (raw AST) | 44.72 ms | 52.50 ms |
| flat wire: touch every cell (Python) | 8.63 ms | 9.58 ms |
| flat wire: minimal Python decode | 32.99 ms | 37.98 ms |

Reading: the flatten is **47 %** of the 1k cell and **96 %** of the 100k
cell; the calling-thread handoff (`C ABI call + free`) is ~7.5 µs (1k)
and ~127 µs (100k); the standalone wire copy (`ctypes.string_at`) is
0.38 µs / 11.5 µs; the Python glue between `artifact.parse` and the
prebound floor is **0.44 µs** at 1k. The numbers agree with the
2026-12-27 receipt (45.3 µs / 9.89 ms cell min on a quieter host;
flatten 21.3 µs / 9.15 ms).

## The remaining pure-Python decode levers

`benchmarks/parse_call_decode_probe.py` — every pure-Python way left to
flatten the JSON-text wire, plus the binding's call floor, interleaved
on the same wire (every decoder asserted equal to `json.loads`).

### 1k lane (40 rounds, 20 iters, load ~219; min / median, µs)

| leg | min | med |
|---|---:|---:|
| `_json_lite.loads(wire)` — baseline flatten | 21.39 | 24.06 |
| `json.loads(wire)` — stdlib | 21.24 | 23.62 |
| tuned container layer (`_json.make_scanner`, inlined fast paths) | 20.36 | 21.29 |
| pure-Python find/slice parser (no C scanner) | 291.00 | 309.57 |
| `pickle.loads(tree)` — binary-wire floor | 7.62 | 7.85 |
| `_json_lite.loads` with `gc.disable()` | 20.61 | 21.11 |
| ctypes noop `parsanol_version()` | 0.36 | 0.40 |
| ctypes `parse+free` — the worker handoff | 6.91 | 15.68 |
| ctypes `parse+read+decode+free` | 9.28 | 17.31 |

- **Tuned container layer: no gain.** A paired in-process A/B against
  `_json_lite.loads` (100 rounds × 100 iters, alternating order):
  baseline min 20.29 / med 21.34 vs tuned min 20.28 / med 21.74; paired
  old−new median **−0.03 µs**, tuned faster in 47/100 rounds. Inlining
  whitespace skips, `memo`/`sys.intern` sweeps and pairs→`dict` are all
  within noise: the cost is the `_json` C scanner re-entering Python
  per container plus object allocation, which the container body does
  not move.
- **Pure-Python parser: 14× slower** (291 µs vs 21 µs). The C scanner's
  `scanstring` + char dispatch is the reason.
- **GC at 1k: no effect** (the tree is below the gen-0 threshold):
  `gc.disable()` 20.61 µs vs the 21.39 µs baseline in the same run (a
  4,000-iteration sweep: 22.1 µs off vs 21.8 µs on). See the 100k lane.
- **ctypes mechanism: 0.36 µs** (`parsanol_version()`); `parse+free`
  is 6.9 µs — the engine's per-thread worker handoff (`with_parser_stack`
  in the cdylib), not the binding.

### 100k lane (5 rounds, 1 iter, load ~225; min / median)

| leg | min | med |
|---|---:|---:|
| `_json_lite.loads(wire)` — baseline flatten | 9.35 ms | 9.72 ms |
| `json.loads(wire)` — stdlib | 9.47 ms | 13.30 ms |
| tuned container layer | 8.94 ms | 11.55 ms |
| pure-Python find/slice parser (no C scanner) | 131.45 ms | 135.10 ms |
| `pickle.loads(tree)` — binary-wire floor | 4.34 ms | 4.53 ms |
| `_json_lite.loads` with `gc.disable()` | 8.20 ms | 8.80 ms |
| ctypes noop `parsanol_version()` | 7.83 µs | 8.42 µs |
| ctypes `parse+free` — the worker handoff | 131.6 µs | 208.9 µs |
| ctypes `parse+read+decode+free` | 433.5 µs | 506.5 µs |

- **Pure-Python parser: 14× slower at 100k too** (131 ms vs 9.35 ms).
- **GC: ~1.4 ms of the 100k flatten (15 %), but not a library lever.** At
  100k the tree allocates tens of thousands of containers, triggering
  cyclic-GC collections during the decode. A paired A/B (16 rounds,
  alternating): gc on min 9.50 / med 10.29 ms vs `gc.disable()` min 8.29
  / med 9.19 ms — paired on−off median **1.41 ms**, off faster in
  14/16; with a deferred `gc.collect()` after re-enabling: 9.16 / 10.04
  ms (the collection is real GC work, not a deferral artefact). At 1k
  the tree is a few hundred containers — below the gen-0 threshold — so
  there is no effect. Disabling GC is a process-global side effect
  (unsafe for concurrent threads) and the tree is GC-tracked
  dicts/lists by contract, so the runtime cannot take it.
- The 5-round ctypes legs are noisy under this load; the ctypes mechanism
  itself is ~0.4 µs (1k table).

## Floors, computed with the measurements

### (i) The Python-side diet — landed (#171)

One parser per `(library, handle)`. The Python glue that remains between
`PargArtifact.parse` and the prebound call+read+decode+loads floor is
**0.44 µs** at 1k (34.89 vs 34.45 µs) — the issue's "~1 µs". Nothing
material is left in the binding: the ctypes mechanism is 0.36 µs and the
parse+free handoff (~7 µs) is inside the cdylib.

### (ii) A batch decoder over a flat-u64 wire — dead (and not this wire)

The shaped-tree wire is **JSON text** (`parsanol_parg_parse_prepared`),
not a flat-u64 array. The flat-u64 C ABI (`parsanol_c_register` +
`parsanol_c_parse_len`) emits the **raw AST**, not the shaped tree, and
is slower at every step on 1.8.34:

- the raw-AST entry: **142 µs** at 1k (19× the prepared shaped-tree
  ABI's 7.5 µs) and **44.7 ms** at 100k;
- 1,159 cells at 1k (400,827 at 100k): touching every cell in Python
  costs **24.9 µs** (8.63 ms at 100k) and a minimal pure-Python decode
  **87.7 µs** (33.0 ms at 100k) — before string reassembly, hash keys
  or the raw-AST → shaped-tree transform.

**Floor of (ii) = 6× today's whole call. Dead** — the C JSON scanner is
already the batch decoder.

### (iii) A compiled binding — unchanged; the only lever that reaches the target

From the 2026-12-27 measurement (`benchmarks/parse_call_floor_iii.py`):
the binary-wire object-construction floor is `pickle.loads` of the same
tree — **7.6–9.7 µs at 1k** (4.37 ms at 100k measured today), i.e.
~10 µs Python-side ≤ 15 µs. Over the existing JSON-text ABI a compiled
extension saves only the ctypes handoff (~3 µs) and still pays the
~21 µs Python-object decode; the target needs a **binary shaped-tree
wire** from the engine. What it needs: (a) an engine C ABI entry that
returns the shaped tree as a binary wire (or a PyO3 extension linking
the engine crate); (b) an abi3 extension in `wheels.yml` — today the
matrix builds pure-Python wheels around a cross-compiled cdylib and
retags `py3-none-any`; (c) the pure-Python path kept as the fallback.
All three are owner decisions (#177) — not attempted here.

### (iv) Nothing

Today's cell on the published wheel: **34.9 µs** min at 1k (64.4 µs med
under load ~226) and **9.64 ms** min at 100k (10.37 ms med).

## Acceptance

**Not met by pure-Python levers.** Python-side overhead is ~22 µs at 1k
(flatten 20.7–21.4 µs, wire read/decode ~1 µs, glue 0.4 µs) and
~9.5 ms at 100k (flatten 9.27 ms). No pure-Python decode variant moves
the flatten (tuned container layer: paired median −0.03 µs; pure-Python
parser 14× slower; GC ~1.4 ms at 100k is a process-global side effect,
not a library lever). The measured floor that meets ≤ 15 µs
Python-side remains lever (iii) over a binary shaped-tree wire, which
needs an engine ABI addition and a compiled extension in the wheel
matrix — the owner's decision on #177.

No runtime source changed in this round: the receipt and the probe
harness are the deliverable.

## Reproduce

```sh
pip install parsanol==1.8.34.0 pytest                     # baseline wheel
python benchmarks/parse_call_bench.py 1k  --rounds 25 --iters 10
python benchmarks/parse_call_bench.py 100k --rounds 20 --iters 1
python benchmarks/parse_call_decode_probe.py 1k 40 20
python benchmarks/parse_call_decode_probe.py 100k 5 1
```
