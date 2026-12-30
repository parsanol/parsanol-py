# The PyO3 binding follow-ups: `VmSession` and free-threaded CPython — receipt (2026-12-30)

Issue `parsanol/parsanol-py#183` (item 2: free-threaded CPython; item 3:
`VmSession` exposure; item 1, the incremental mask stepper, shipped in
#184). Engine: the pinned `parsanol-rs` `36de076a` (release 1.8.38 —
rs#1155 `VmSession`, rs#1168 `mask_advance_into`, rs#1169 incremental
normalize cache, rs#1172 binary shaped-tree wire). PyO3 0.30.1,
`abi3-py39`.

Host: shared macOS 23.1.0, Apple M1 Max (10 cores); other sessions kept
the host under heavy load throughout (**load average ~60–110**; `uptime`
recorded beside every table). CPython 3.14.11 free-threaded (uv venv),
CPython 3.14.6 (Homebrew, GIL) and CPython 3.10.5 (venv, GIL).

## VmSession: an edit re-parses and re-shapes only the changed region

`parsanol.VmSession` (`src/parsanol/session.py`) wraps the extension's
`parsanol._native.VmSession`. `benchmarks/pyo3_vmsession_bench.py` on the
408,260-byte ISO 10303-11 schema
(`geometric_model_schema.exp`) with the expressir grammar
(`expressir_artifact_entry_grammar.json`, 182,826 B): CPython 3.10.5
(GIL), engine 1.8.38, load 59.2 83.9 61.7, medians.

| leg | call | derivation (`last_derive_us`) | shape (`last_shape_us`) | Python build (`last_build_us`) |
|---|---:|---:|---:|---:|
| session open (decode + bytecode compile) | 171 ms | — | — | — |
| cold `parse` | 590 ms | 215 ms | 350 ms | 19 ms |
| `parse_with_edit` (insert 23 B comment mid-document) | **52 ms** | **5.52 ms** | **2.1 ms** | 36 ms |
| fresh `VmSession.parse` of the edited text | 626 ms | 246 ms | 358 ms | 20 ms |
| public `_ffi.parse_shaped(grammar, edited)` | 2,280 ms | — | — | — |

- Derivation: **5.52 ms vs 246 ms fresh (~45×)**; shape pass: **2.1 ms vs
  358 ms fresh (~170×)**; end-to-end **12.04×** (626 / 52 ms). The edit's
  remaining time is the O(n) Python object build (36 ms). 103,752 memo
  entries on the cold parse; `cold` false and `hits`/`stores`/
  `kept_prefix`+`shifted_suffix` non-zero on the edit.
- Incremental shape: cold parse `normalize 30,051 hits / 487,629 misses`;
  the edit `normalize 720 hits / 372 misses`. The persistent scratch
  arena is reset on a cold parse, a session compaction, a rejected input,
  or when its pools exceed 4× the live session arena + 65,536 entries.
- A 5-edit sequence on one session (insert comments at different offsets)
  returned the identical tree to a fresh parse at **every** step; edit
  call median **93 ms** (derivation 4.09 ms, shape 1.5 ms, normalize 720
  hits / 255 misses at the last step), compactions 0.
- Why the engine `NormalizeCache` runs over the walker-layout re-encode
  (not directly on the engine `VmSession::normalize`): the engine's
  `normalize` transforms the VM raw tree, whose capture keys are interned
  per program (`intern_string_index`, deduped), while the fresh parse
  path (`PortableParser` + `to_parslet_compatible`, what
  `PargArtifact.parse` / `parse_shaped` use) stores each hash key as a
  fresh string-pool entry (`store_hash` does not register keys), and the
  transform's sequence repetition detection compares key pool indexes.
  Probed against 1.8.38 on `{"a": "b"}` over the JSON grammar: the walker
  tree is the merged member hash (`string` slice `"a"` then `"b"`,
  last-wins), while `VmSession::normalize` yields the repetition array
  `{"object":{"member":[{"string":...},str:"",slice:":",slice:" ",{"string":...}]}}`.
  Switching to `session.normalize` alone would therefore break the Python
  parity tests. The binding keeps the walker-layout re-encode, makes it
  incremental with a cache keyed by raw VM container identity
  (`(pool_index, length, kind)` -> re-encoded node in the persistent
  scratch arena; the engine's session keeps untouched containers at the
  same identity across an edit), shifts the scratch arena's `InputRef`s by
  the edit delta (`AstArena::shift_input_refs`, the same call the engine
  makes), and drives the engine's `NormalizeCache` over the re-encoded
  tree. Every fixture accept case, the edit sequence, the multibyte-edit
  case and the 408 KB schema compare equal to a fresh parse.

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
| **3.14.11 free-threaded** (load 84.0 85.5 64.4) | 3,172 / 758 ms | **4.16×** | 3,549 / 893 ms | **4.13×** |
| 3.14.6 GIL (load 81.8 84.9 66.6) | 1,283 / 342 ms | 3.65× | 1,647 / 1,378 ms | 1.12× |
| 3.10.5 GIL (load 89.0 86.6 66.1) | 2,107 / 451 ms | 4.17× | 1,802 / 1,332 ms | 1.27× |

Reading: on free-threaded CPython both lanes clear the ≥3× four-thread
acceptance (parse 4.16×, mask 4.13×) even on a host at load ~64–85; the
absolute medians are inflated by external host load, the interleaved
ratios are the figure. On the GIL builds the parse lane still scales
because the engine call detaches; the mask lane holds the GIL per step
and shows ~1.1–1.3× (serialized). The free-threaded leg is the direct
measurement: 4-thread wall time against 1-thread wall time in the same
interleaved rounds.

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

Suites (engine 1.8.38): full `pytest tests -q` on 3.10.5 (GIL)
**209 passed, 9 skipped**; on 3.14.11 free-threaded **212 passed,
6 skipped**.

## What landed

- `ext/parsanol_native/src/lib.rs`: `VmSession` pyclass (compile once,
  `parse`, `parse_with_edit`/`edit`, `stats`, `close`, properties,
  `gil_used = false`), incremental `reencode_for_shape` (raw-identity
  cache) + engine `NormalizeCache` over a persistent scratch arena +
  direct shaped-AST-to-Python build with a newline table, `parking_lot` +
  `lock_py_attached` on all Python-attached locks (including the PSW1
  string/plan caches merged from #186), `catch_unwind` around grammar
  decode/compile.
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
- **Python object build remains O(n)**: the edit call's 52 ms on the
  408 KB schema is now dominated by building the Python tree (36 ms);
  the derivation (5.5 ms) and shape pass (2.1 ms) are incremental.
- **Engine-side duplicate-label normalize**: `VmSession::normalize`
  still transforms the VM raw key layout, so the binding keeps the
  walker-layout re-encode in front of `NormalizeCache`; if the engine's
  repetition detection compared key strings (or exposed a walker-layout
  normalize), the re-encode cache could be dropped.
