# The shaped-tree wire floor: the binary shaped-tree wire — receipt (2026-12-30)

Issue `parsanol/parsanol-rs#1172` (the Python side of the engine's binary
`PSW1` shaped-tree wire; the engine receipt is
`parsanol-rs/benchmarks/published/results/2026-12-30-shaped-wire-floor.md`).

Runtime: the `feat/pyo3-shared-wire-1172` tree at engine 1.8.36 with the
engine branch `feat/shaped-wire-floor-1172` overlaid into `tmp/engine`
(`548277a` wire + C ABI, `bcc6ef1` worker-side encode + encoder diet).
The vendored cdylib and the PyO3 extension (`parsanol/_native.abi3.so`,
PyO3 0.30.1, abi3-py39) are built from that engine tree. CPython 3.10.5
(venv `~/src/parsanol/scratch/venv-1836`). The 1.8.36 baseline is the
published wheel installed in that venv (`parsanol 1.8.36.0`).

Ride: this branch ships in the 1.8.38 engine train — the pinned engine
commit is `36de076a6ad00d9ea302d900401cabfa741d99b1` (crates 1.8.38,
tag `parsanol-v1.8.38`), which carries the PSW1 wire (engine PR
parsanol/parsanol-rs#1183, merged as `c51599f`) together with every
prior engine change; the tree was re-verified locally against that
commit (25/25 `tests/test_pyo3_binding.py`).

Host: shared macOS 23.1.0, Apple M1 Max (10 cores), 75 users; every
table carries the `uptime` line its run printed. The comparator is
calling-thread CPU (`thread_time_ns`) per call, interleaved legs — the
same comparator as `benchmarks/receipts/2026-12-30-pyo3-binding.md`. The
ctypes baseline leg calibrates the host against that receipt: 1k 30.24
vs 30.02 µs, 100k 9.43 vs 9.52 ms.

## What changed

- **Engine**: `parsanol::parg::binary_wire` (`PSW1`): typed tokens with
  per-wire key/string/shape tables (3,476 → 1,574 B at 1k, 1,061,094 →
  259,124 B at 100k); C ABI doors `parsanol_parg_parse_binary`,
  `parsanol_parg_parse_prepared_binary`, `parsanol_parg_binary_free`. The
  JSON wire stays the default for existing callers. Both wires encode
  inside the parser-worker call.
- **Extension** (`ext/parsanol_native/src/lib.rs`): `parse_shaped` and
  `PackedArtifact.parse_shape` now decode the binary wire
  (`binary_wire_to_py`): flat shape table, a bounded cross-call intern
  cache for the table strings (Python `str`s are immutable), a bounded
  cache of decoded wire plans keyed by the table bytes, and a cached
  small-int table (0..=256). The pre-`#1172` JSON decoder is kept as
  `parse_shaped_json` — the JSON-wire reference and the in-process A/B
  leg. `PargArtifact.parse` calls the eligible extension directly and
  `_grammar_json` answers a cached entry without `_entry` first.
- `ext/parsanol_native/Cargo.lock`: the path dependency version synced to
  the pinned 1.8.36 tree (it still said 1.8.35).

## The harness

`benchmarks/pyo3_binary_wire_bench.py` — interleaved legs, one batch per
leg per round, `thread_time_ns` per call. Parity is asserted before
timing (binary == JSON == ctypes tree; the same refusal for a rejected
input; routing through `artifact.parse` unchanged). The 1.8.36 JSON-wire
leg runs the same extension with `parse_shaped` swapped to
`parse_shaped_json` (the exact pre-`#1172` decode path).

    python3 benchmarks/pyo3_binary_wire_bench.py 1k --rounds 25 --iters 5
    python3 benchmarks/pyo3_binary_wire_bench.py 100k --rounds 15 --iters 1

### 1k lane (final build; load 27.39 39.45 47.30; µs/call)

| leg | cpu-min | cpu-med |
|---|---:|---:|
| `_native.parse_shaped` (binary wire, NEW) | 11.01 | 25.00 |
| `_native.parse_shaped_json` (JSON wire, 1.8.36) | 18.68 | 38.86 |
| `_ffi.parse_shaped` (binary, NEW) | 11.37 | 25.27 |
| **`artifact.parse` (binary, NEW) — THE CELL** | **11.01** | **28.16** |
| `artifact.parse` (JSON wire, 1.8.36 path) | 18.89 | 51.35 |
| `artifact.parse` (ctypes) — baseline | 38.46 | 48.59 |
| C ABI JSON parse+free (worker handoff) | 4.06 | 12.35 |
| C ABI binary parse+free (worker handoff) | 5.04 | 10.56 |
| `pickle.loads(tree)` — object floor | 9.67 | 10.32 |
| `lite_loads(wire)` — the ctypes flatten | 21.14 | 22.73 |

The host had bursty contention through the session (medians 16–34 µs);
the cpu-min is stable across repeats on the final build: **10.44, 10.72,
11.01, 11.13 µs** (three runs at load 26.20 and the run above), with a
cleaner earlier repeat at load 26.47–26.94 reading **9.28 µs min /
11.47 µs med** (`_native.parse_shaped` 9.67/12.53, JSON-wire cell
16.04/20.08, JSON handoff 3.81/6.46, binary handoff 4.58/7.05,
pickle 8.00/9.51, ctypes 30.24/36.76). The published 1.8.36 wheel on
this host (load 33.00, `benchmarks/pyo3_parse_bench.py`) read
**22.29 µs** cell (18.94 native, handoff 6.15, pickle 8.92; receipt:
18.36 µs at load 49).

Acceptance at 1k: cell **≤ 12 µs — met** (11.01 min in the table above;
9.28–11.13 min across repeats); Python-side = cell − handoff =
11.01 − 5.04 = **5.97 µs ≤ 8 µs — met** (6.32 against the JSON handoff).

### 100k lane (final build; load 27.38 30.29 31.19; ms/call)

| leg | cpu-min | cpu-med |
|---|---:|---:|
| `_native.parse_shaped` (binary wire, NEW) | 3.361 | 3.728 |
| `_native.parse_shaped_json` (JSON wire, 1.8.36) | 5.676 | 6.775 |
| `_ffi.parse_shaped` (binary, NEW) | 3.344 | 3.917 |
| **`artifact.parse` (binary, NEW) — THE CELL** | **3.322** | **3.670** |
| `artifact.parse` (JSON wire, 1.8.36 path) | 5.767 | 7.245 |
| `artifact.parse` (ctypes) — baseline | 8.842 | 9.684 |
| C ABI JSON parse+free (worker handoff) | 0.131 | 0.160 |
| C ABI binary parse+free (worker handoff) | 0.036 | 0.053 |
| `pickle.loads(tree)` — object floor | 3.959 | 4.599 |
| `lite_loads(wire)` — the ctypes flatten | 8.257 | 9.068 |

Repeats on the final build: 3.322, 3.590, 3.562 ms min. The published
1.8.36 wheel on this host (load 20.64–24.30) read **6.217 ms** cell
(receipt: 6.05 ms at load 49; ctypes baseline 9.582 vs the receipt's
9.52). **3.322 ms beats the `pickle.loads` floor of the same tree**
(3.959 ms) — the binary decode builds the objects faster than the
unpickler.

Acceptance at 100k: cell **≤ 4.5 ms — met** (3.322 ms min; 3.562/3.590
repeats); Python-side 3.322 − 0.036 = **3.29 ms**.

### Decode-only probe

A temporary in-process door decoded the same wire bytes (no engine
handoff; load 25.73): 1k binary **5.05 µs** vs JSON wire 10.46 µs vs
`pickle.loads` 6.56 µs; 100k binary **3.446 ms** vs JSON wire 8.374 ms
vs `pickle.loads` 6.558 ms (that pickle floor is a different tree — the
JSON-decoded one, whose shared key strings pickle smaller; the cell
table above compares the engine tree). The plan cache + intern cache +
small-int table took the 1k decode from 6.84 to 5.05 µs.

### Engine-side encode

`parsanol/examples/binary_wire_probe.rs` on the same documents (load
43.88 49.06 51.90): 1k JSON wire 3,476 B vs binary 1,574 B (0.453×),
encode 4.44 vs 5.22 µs; 100k 1,061,094 B vs 259,124 B (0.244×), encode
1,575 vs 1,703 µs. Both encodes run on the worker.

## Tests and parity

- `pytest tests -q` with the extension + vendored cdylib and the
  workspace corpus linked: **185 passed, 13 skipped** (the 13 skips are
  the environment-gated ones: torch, explicit-policy/old libraries). New
  pin: `test_the_binary_wire_matches_the_json_wire` (accepted trees of
  both wires and the artifact path are equal across documents; refusals
  are None on both; the failure wire is equal to the ctypes path).
  The pre-existing compiled-vs-ctypes parity pins (`test_pyo3_binding.py`,
  `test_parse_call_diet.py`, `test_native_context.py`) pass unchanged.
- Engine: `parg_binary_wire` 6 passed (round-trip every value kind in
  key order, extreme numbers, table dedupe, malformed wires, C ABI
  parity on the fixture / one-shot / rejection / packed entry);
  `parg_c_abi` 7 passed.
- Failure wires, error messages and values are unchanged: the failure
  wire is still produced by the engine's `parsanol_parg_error*` doors,
  untouched, and the new binary door returns NULL on rejection/error
  exactly as the JSON door does.
