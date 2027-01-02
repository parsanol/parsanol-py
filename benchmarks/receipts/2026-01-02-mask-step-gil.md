# The compiled mask step releases the GIL around the engine work — receipt (2026-01-02)

Issue `parsanol-py#205` (follow-up to `parsanol-rs#1230`): on GIL builds the
compiled PyO3 binding held the interpreter across `mask_step` /
`mask_advance`, so separate Python threads stepping separate
`MaskSession` handles serialised on the GIL while the ctypes fallback
released it per call. Engine: the pinned `parsanol-rs` 1.8.46 release
tree (`ext/parsanol_native` builds against `tmp/engine`, `parsanol` 1.8.46
rlib). PyO3 0.30.1, `abi3-py39`, CPython 3.15.3 (GIL build).

Host: shared Apple M5 Max (18 cores), macOS 27.2; other sessions loaded
the host throughout (load averages 9.5–11.0 recorded beside the tables).

## What

`ext/parsanol_native/src/lib.rs` releases the interpreter (`py.detach`)
around the pure-engine portions of every mask step, keeping the wire
byte-identical:

- `step_with_hint`: the tracked mask build (`mask_for_wire_update` /
  `mask_advance_wire_update`), the tracked wire write (`write_mask_wire`
  into the fresh, not-yet-exposed `bytes` buffer), the direct-path build
  (`mask_for_wire_into` / `mask_advance_into`), and the zero-capacity
  wire-sizing call.
- `advance_forced_impl`: the forced run (`mask_advance_forced_into`).
- The session's `parking_lot::Mutex` stays held across the detached call;
  a competing call on the same session waits through
  `MutexExt::lock_py_attached` (detached while blocking). The fresh
  `PyBytes` buffer is owned by the calling frame and not reachable from
  Python while the engine fills it.

`mask_update` (rs#1231) and `mask_open` already detached.

## Thread scaling — separate sessions from Python threads

`benchmarks/pyo3_mask_threads.py` (vocab 32,768; a deep nested-array JSON
prefix of depth 6,000, a whole-prefix step that spends ~1 ms in the
engine; 20 steps per worker; 4 passes; median masks/s; interleaved legs;
load 9.5–9.7):

| leg | build | W=1 | W=2 | W=4 |
|---|---|---:|---:|---:|
| A | baseline (GIL held) | 963 | 939 (0.98×) | 837 (0.87×) |
| B | baseline (GIL held) | 917 | 936 (1.02×) | 934 (1.02×) |
| A | **candidate (GIL released)** | 965 | 1,889 (1.96×) | 3,085 (3.20×) |
| B | **candidate (GIL released)** | 965 | 1,930 (2.00×) | 3,021 (3.13×) |

The GIL-held binding is flat at one worker's throughput (0.87–1.02×);
the GIL-released binding scales near-linearly to 4 workers (3.13–3.20×
at W=4). Single-worker throughput is unchanged (963 / 917 vs 965 / 965
masks/s; the host-load spread is larger than any per-step delta).

## Per-step delta — the fast paths stay competitive

Calling-thread CPU (`time.thread_time_ns`) per step, 32k-vocab JSON
artifact, 8 interleaved baseline/candidate pairs (load 10–11), reported as
min / median across the 8 runs:

| path | baseline min / median | candidate min / median | delta (min) |
|---|---:|---:|---:|
| changed-wire walk (28-prefix trajectory, tracked build + wire write) | 1509 / 1532 ns | 1523 / 1532 ns | +14 ns (~0.9%) |
| cached-wire unchanged step (returns the previous `bytes` object) | 192 / 195 ns | 204 / 208 ns | +12 ns (~6%) |
| incremental `mask_advance` (4,000 single-char steps) | 2100 / 2111 ns | 2110 / 2127 ns | +10 ns (~0.5%) |

The cost of releasing and re-acquiring the GIL around an uncontended
engine call is ~10–15 ns per detached section; the cached-wire reuse path
(one detached section) pays +12 ns on a ~195 ns step, the changed-wire
step (two detached sections) is within run-to-run noise, and the
incremental advance pays +10 ns on a ~2.1 µs step. (Outlier runs at
265–305 ns were host preemption spikes, not in the mins.)

## Tests

`tests/test_mask_gil.py` (5 tests; runs on the GIL build):

- `test_a_mask_step_releases_the_gil` (tracked path),
- `test_mask_advance_releases_the_gil`,
- `test_mask_advance_forced_releases_the_gil`,
- `test_the_direct_path_step_releases_the_gil` (a sealed one-rule
  any-byte artifact whose dense mask turns sparse tracking off, so the
  second step takes `mask_for_wire_into`),
- `test_separate_sessions_from_threads_match_the_serial_wires` (four
  threads open their own sessions and every wire equals the serial
  reference).

The four release assertions are deterministic: a worker thread blocks on
a gate opened immediately before the call, and with `sys.setswitchinterval`
widened the worker can only set its `seen` flag while the C entry is
detached. All four fail on the baseline binding and pass on this change.
The mask and binding suites (`test_pyo3_binding.py`, `test_mask_forced.py`,
`test_mask_update.py`, `test_mask_accepting.py`, `test_mask_step_diet.py`,
`test_mask_gil.py`) total 55 passed.
