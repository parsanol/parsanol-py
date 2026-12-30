# The PyO3 binding follow-ups: `VmSession` and free-threaded CPython — receipt (2026-12-30)

Issue `parsanol/parsanol-py#183` (item 2: free-threaded CPython; item 3:
`VmSession` exposure; item 1, the incremental mask stepper, shipped in
#184). Engine: the pinned `parsanol-rs` `a1e7221` (release 1.8.37 —
rs#1155 `VmSession`, rs#1168 `mask_advance_into`; the rs#1169 normalize
cache is **not** in this engine). PyO3 0.30.1, `abi3-py39`.

Host: shared macOS 23.1.0, Apple M1 Max (10 cores); other sessions kept
the host under heavy load throughout (**load average ~60–110**; `uptime`
recorded beside every table). CPython 3.14.11 free-threaded (uv venv),
CPython 3.14.6 (Homebrew, GIL) and CPython 3.10.5 (venv, GIL).

## VmSession: an edit re-parses only the changed region

`parsanol.VmSession` (`src/parsanol/session.py`) wraps the extension's
`parsanol._native.VmSession`. `benchmarks/pyo3_vmsession_bench.py` on the
408,260-byte ISO 10303-11 schema
(`geometric_model_schema.exp`) with the expressir grammar
(`expressir_artifact_entry_grammar.json`, 182,826 B): CPython 3.10.5
(GIL), load 82.4 90.1 84.2, medians.

| leg | call | derivation (`last_derive_us`) | shape (`last_shape_us`) | Python build (`last_build_us`) |
|---|---:|---:|---:|---:|
| session open (decode + bytecode compile) | 304 ms | — | — | — |
| cold `parse` | 1,252 ms | 611 ms | 570 ms | 64 ms |
| `parse_with_edit` (insert 23 B comment mid-document) | **699 ms** | **9.56 ms** | 508 ms | 57 ms |
| fresh `VmSession.parse` of the edited text | 1,414 ms | 642 ms | — | — |
| public `_ffi.parse_shaped(grammar, edited)` | 4,540 ms | — | — | — |

- Derivation: **9.56 ms vs 642 ms fresh (~67×)**; end-to-end **2.02×**
  (1,414 / 699 ms). 103,752 memo entries on the cold parse; `cold` false
  and `hits`/`stores`/`kept_prefix`+`shifted_suffix` non-zero on the edit.
- A 5-edit sequence on one session (insert comments at different offsets)
  returned the identical tree to a fresh parse at **every** step; edit
  call median **693 ms** (derivation 3.82 ms at the last step),
  compactions 0.
- The shaped-tree pass (re-encode + `to_parslet_compatible` + Python
  object build) is **O(n) per call** because the engine's incremental
  normalize cache (rs#1169) lands after 1.8.37 — that is the 699 ms vs
  the 9.6 ms derivation. Wiring `normalize` is the follow-up when the
  engine pin moves.
- Why the re-encode: `to_parslet_compatible` detects its sequence
  repetition arrays by comparing interned hash-key pool indexes. The VM's
  `store_hash_indexed_key` reuses a per-program deduped key index while
  `PortableParser`'s `store_hash` does not register keys, so the same raw
  tree shapes differently for duplicate capture labels (the JSON grammar
  captures both an object key and its string value as `string`).
  `reencode_for_shape` rebuilds the raw tree in a scratch arena with the
  walker's key layout before the transform, and every fixture accept case,
  the edit sequence and the 408 KB schema compare equal to a fresh parse.

## Free-threaded CPython (3.14t)

`#[pymodule(gil_used = false)]` emits `Py_MOD_GIL_NOT_USED`: importing the
extension on 3.14t leaves `sys._is_gil_enabled()` false (pinned by
`tests/test_free_threaded.py`, including a `-W error::RuntimeWarning`
subprocess). Every Python-attached lock is `parking_lot::Mutex` acquired
through `MutexExt::lock_py_attached` (a contended lock detaches while
blocking); engine work runs under `py.detach`; `Drop` uses `get_mut()`.
Engine audit: global state is `OnceLock`/`Mutex`/`thread_local`
(`C_LAST_ERROR`, regex caches, `PargArtifact` lazies); a mask session owns
its `Mutex<SessionOracle>`; the parser worker is per-calling-thread; one
session serializes its own calls on its lock, separate sessions run in
parallel.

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
| **3.14.11 free-threaded** (load 63.9 75.4 75.5) | 4,906 / 1,019 ms | **4.41×** | 3,510 / 1,078 ms | **3.63×** |
| 3.14.6 GIL (load 72.9 74.5 75.1) | 2,177 / 812 ms | 2.68× | 6,834 / 2,998 ms | 2.46× |
| 3.10.5 GIL (load 97.6 81.8 77.8) | 7,929 / 2,265 ms | 4.16× | 5,848 / 2,272 ms | 2.70× |

Reading: on free-threaded CPython both lanes clear the ≥3× four-thread
acceptance (parse 4.41×, mask 3.63×) even on a host at load ~64–75; the
absolute medians are inflated by external host load, the interleaved
ratios are the figure. On the GIL builds the parse lane still scales
because the engine call detaches; the mask lane holds the GIL per step.
Note that on an oversubscribed host the GIL control's mask speedup is not
a clean 1×: four runnable threads of a process receive more OS scheduling
share than one, so a GIL-serialized workload can still finish faster in
wall clock against a starved single thread (the single-thread medians also
vary with the external load from leg to leg and are not comparable across
rows). The free-threaded leg is the direct measurement: 4-thread wall time
against 1-thread wall time in the same interleaved rounds.

## Tests

- `tests/test_pyo3_vmsession.py`: fixture accept-case parity sweep, an
  edit sequence (replace/insert/delete) with reuse counters and fresh
  parse parity, duplicate capture label shaping, error recovery, an edit
  that does not fit falling back to a cold parse, grammar forms/open
  errors, lifecycle/closed errors, context manager, type/encoding errors,
  one-session concurrent parses, separate-session threads.
- `tests/test_free_threaded.py` (3.14t only): GIL stays disabled on
  import, 4-thread scaling floors for parse calls and mask sessions,
  concurrent VM-session edits.
- `tests/test_load_gate.py`: subtracts the stdlib
  `ctypes -> sysconfig -> threading` baseline on 3.13/3.14 before
  requiring parsanol's import to add nothing.

Suites: full `pytest tests -q` on 3.10.5 (GIL) **207 passed, 9 skipped**;
on 3.14.11 free-threaded **210 passed, 6 skipped**.

## What landed

- `ext/parsanol_native/src/lib.rs`: `VmSession` pyclass (compile once,
  `parse`, `parse_with_edit`/`edit`, `stats`, `close`, properties,
  `gil_used = false`), `reencode_for_shape` + direct shaped-AST-to-Python
  build with a newline table, `parking_lot` + `lock_py_attached` on all
  Python-attached locks, `catch_unwind` around grammar decode/compile.
- `src/parsanol/session.py`, `src/parsanol/__init__.py`: public
  `VmSession` wrapper and lazy export.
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
- **Incremental shape pass**: engine rs#1169 (`normalize`) is not in the
  pinned 1.8.37; the end-to-end edit advantage is bounded by the O(n)
  shaped-tree pass until the pin moves.
