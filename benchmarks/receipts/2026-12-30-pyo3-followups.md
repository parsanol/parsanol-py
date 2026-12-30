# The PyO3 binding follow-ups: `VmSession` and free-threaded CPython — receipt (2026-12-30)

Issue `parsanol/parsanol-py#183` (item 2: free-threaded CPython; item 3:
`VmSession` exposure; item 1, the incremental mask stepper, shipped in
#184) and `parsanol/parsanol-py#188` (the shape path moved to the engine's
`VmSession::normalize`). Engine: the pinned `parsanol-rs` `b1f612c` (release
1.8.39 — rs#1155 `VmSession`, rs#1168 `mask_advance_into`, rs#1169
incremental normalize cache, rs#1172 binary shaped-tree wire, rs#1188
canonical key interning and last-wins sibling merge). PyO3 0.30.1,
`abi3-py39`.

Host: shared macOS 23.1.0, Apple M1 Max (10 cores); other sessions loaded
the host throughout (the load average is recorded beside every table).
CPython 3.14.11 free-threaded (uv venv), CPython 3.14.6 (Homebrew, GIL)
and CPython 3.10.5 (venv, GIL).

## VmSession: an edit re-parses and re-shapes only the changed region

`parsanol.VmSession` (`src/parsanol/session.py`) wraps the extension's
`parsanol._native.VmSession`. `benchmarks/pyo3_vmsession_bench.py` on the
408,260-byte ISO 10303-11 schema
(`geometric_model_schema.exp`) with the expressir grammar
(`expressir_artifact_entry_grammar.json`, 182,826 B): CPython 3.10.5
(GIL), engine 1.8.39, load 30.4 25.0 23.5, medians.

| leg | call | derivation (`last_derive_us`) | shape (`last_shape_us`) | Python build (`last_build_us`) |
|---|---:|---:|---:|---:|
| session open (decode + bytecode compile) | 141 ms | — | — | — |
| cold `parse` | 261 ms | 162 ms | 87 ms | 9 ms |
| `parse_with_edit` (insert 23 B comment mid-document) | **15 ms** | **3.39 ms** | **0.2 ms** | 8 ms |
| fresh `VmSession.parse` of the edited text | 257 ms | 159 ms | 89 ms | 8 ms |
| public `_ffi.parse_shaped(grammar, edited)` | 810 ms | — | — | — |

- Derivation: **3.39 ms vs 159 ms fresh (~47×)**; shape pass: **0.2 ms vs
  89 ms fresh (~450×)**; end-to-end **16.79×** (257 / 15 ms). The edit's
  remaining time is the O(n) Python object build (8 ms). 103,752 memo
  entries on the cold parse; `cold` false and `hits`/`stores`/
  `kept_prefix`+`shifted_suffix` non-zero on the edit.
- The shape pass is the engine's own incremental `VmSession::normalize`
  (rs#1169 `NormalizeCache`, keyed by raw container identity over the
  session arena): cold parse `normalize 30,051 hits / 465,876 misses`; the
  edit `normalize 720 hits / 372 misses` (`normalize_hits` /
  `normalize_misses` come from `VmSession::normalize_stats()`).
- A 5-edit sequence on one session (insert comments at different offsets)
  returned the identical tree to a fresh parse at **every** step; edit
  call median **16 ms** (derivation 3.65 ms, shape 0.2 ms, normalize 720
  hits / 255 misses at the last step), compactions 0.
- Parity with the fresh parse path (`PargArtifact.parse` / `parse_shaped`)
  is guaranteed by engine rs#1188: `store_hash` interns capture keys
  canonically and a sequence of sibling hashes merges last-wins, so the VM
  raw key layout and the walker's agree and the old duplicate-key
  repetition heuristic is gone. (On 1.8.38 / `36de076a`, which predates
  rs#1188, `VmSession::normalize` diverged from the walker on duplicate
  capture labels — `{"a": "b"}` shaped to a repetition array — and #187
  carried a binding-side walker-layout re-encode in front of the engine
  `NormalizeCache`. #188 removed that re-encode: the session now calls
  `VmSession::normalize(input)` directly.) Every fixture accept case, the
  edit sequence, the multibyte-edit case and the 408 KB schema compare
  equal to a fresh parse.

## Free-threaded CPython (3.14t)

`#[pymodule(gil_used = false)]` emits `Py_MOD_GIL_NOT_USED`: importing the
extension on 3.14t leaves `sys._is_gil_enabled()` false (pinned by
`tests/test_free_threaded.py`, including a `-W error::RuntimeWarning`
subprocess). Every Python-attached lock is `parking_lot::Mutex` acquired
through `MutexExt::lock_py_attached` (a contended lock detaches while
blocking); engine work runs under `py.detach`; `Drop` uses `get_mut()`.
Engine audit: global state is `OnceLock`/`Mutex`/`thread_local`
(`C_LAST_ERROR`, regex caches, `PargArtifact` lazies, the PSW1 string and
plan caches from #186); a mask session owns its `Mutex<SessionOracle>`;
the parser worker is per-calling-thread; one session serializes its own
calls on its lock, separate sessions run in parallel.

### 4-thread scaling (`benchmarks/pyo3_free_threaded.py`)

Separate parse calls (`PargArtifact.parse`, 51,115-byte JSON document, 16
tasks) and separate mask sessions (128 tasks: 3 passes each of
`mask_step(session, "")` rewind + 91 `mask_advance` calls over the 91-byte
JSON document, 2048-token vocabulary) run on 1 vs 4 threads, interleaved
per round; medians of 7 rounds (3.14t) / 5 rounds (GIL controls). Sessions
are opened **before** the timer starts (`mask_open` ~16 ms), so the timed
region is the per-task work only. A common `mask_advance` is ~0.6 µs, the
step that completes the JSON document (the mask at a complete value
probing the root's children) is ~3–5 ms and dominates a pass; the mask
workload therefore exercises the engine mask session rather than Python
call overhead.

| interpreter | parse 1-thread / 4-thread (medians) | parse speedup | mask 1-thread / 4-thread (medians) | mask speedup |
|---|---:|---:|---:|---:|
| **3.14.11 free-threaded** (load 27.9 24.8 23.5) | 579 / 186 ms | **3.07×** | 978 / 266 ms | **3.68×** |
| 3.14.6 GIL (load 25.9 24.5 23.4) | 575 / 192 ms | 3.00× | 985 / 973 ms | 1.01× |
| 3.10.5 GIL (load 26.2 24.7 23.5) | 597 / 205 ms | 3.16× | 1,096 / 1,117 ms | 0.98× |

Reading (engine 1.8.39, load ~23–28): the free-threaded leg clears the ≥3×
four-thread acceptance on both lanes (parse 3.07×, mask 3.68×). The parse
lane scales ~3.0–3.2× on every interpreter because the engine parse runs
detached from the interpreter; the mask lane holds the GIL per step on the
GIL builds and is serialized (1.01× / 0.98×) against 3.68× free-threaded.
The free-threaded leg is the direct measurement: 4-thread wall time
against 1-thread wall time in the same interleaved rounds.

## Tests

- `tests/test_pyo3_vmsession.py`: fixture accept-case parity sweep, an
  edit sequence (replace/insert/delete) with reuse counters, normalize
  cache hits and fresh parse parity, multibyte-edit slice shifting,
  duplicate capture label shaping, error recovery, an edit that does not
  fit falling back to a cold parse, grammar forms/open errors,
  lifecycle/closed errors, context manager, type/encoding errors,
  one-session concurrent parses, separate-session threads.
- `tests/test_free_threaded.py` (3.14t only): GIL stays disabled on
  import, 4-thread scaling floors for parse calls and mask sessions,
  concurrent VM-session edits.
- `tests/test_load_gate.py`: subtracts the stdlib
  `ctypes -> sysconfig -> threading` baseline on 3.13/3.14 before
  requiring parsanol's import to add nothing.

Suites (engine 1.8.39): full `pytest tests -q` on 3.10.5 (GIL)
**209 passed, 9 skipped**; on 3.14.11 free-threaded **212 passed,
6 skipped**.

## What landed

- `ext/parsanol_native/src/lib.rs`: `VmSession` pyclass (compile once,
  `parse`, `parse_with_edit`/`edit`, `stats`, `close`, properties,
  `gil_used = false`), the shape pass through the engine's
  `VmSession::normalize` (rs#1169; `normalize_stats()` for
  `normalize_hits`/`normalize_misses`) + direct shaped-AST-to-Python
  build with a newline table, `parking_lot` + `lock_py_attached` on all
  Python-attached locks (including the PSW1 string/plan caches merged
  from #186), `catch_unwind` around grammar decode/compile. #188 removed
  the binding-side walker-layout re-encode (`reencode_for_shape`,
  `ReencodeKey`, the scratch arena) once the 1.8.39 pin carried rs#1188;
  the normalized tree is read from the session arena.
- `src/parsanol/session.py`, `src/parsanol/__init__.py`: public
  `VmSession` wrapper and lazy export; `stats()` reports
  `normalize_hits` / `normalize_misses`.
- `scripts/vendor_engine.sh`: free-threaded staging as `_native<EXT_SUFFIX>`
  when `Py_GIL_DISABLED`.
- `.github/workflows/ci.yml`: `test-free-threaded` job on ubuntu-22.04
  with `actions/setup-python@v5` `python-version: '3.14t'` running the
  full suite (PyO3 0.30.1 refuses free-threaded CPython below 3.14 at
  build time, so 3.14t, not 3.13t).
- `tests/test_pyo3_vmsession.py`, `tests/test_free_threaded.py`,
  `tests/test_load_gate.py`; benchmarks `pyo3_vmsession_bench.py` and
  `pyo3_free_threaded.py`; README.

## Open follow-ups

- **Free-threaded wheels**: the published abi3 wheels are GIL-ABI
  (`abi3` does not load on 3.14t — different `PyObject` layout); a
  free-threaded wheel matrix in `wheels.yml` is a separate change.
- **Python object build remains O(n)**: the edit call's 15 ms on the
  408 KB schema is dominated by building the Python tree (8 ms); the
  derivation (3.4 ms) and shape pass (0.2 ms) are incremental.
