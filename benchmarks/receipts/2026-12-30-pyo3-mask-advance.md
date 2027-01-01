# The compiled binding's incremental mask stepper and the mask-call diet — 2026-12-30

Issue `parsanol-py#183` (incremental mask stepper) and the Python half of
`parsanol-rs#1168`. Engine: the `rs#1168` engine branch
(`SessionOracle::mask_advance_into`, C ABI `parsanol_mask_advance_into`).

## What

- **`mask_advance(handle, token, *, context=None)`** (`parsanol._ffi`, the
  public entry) and **`MaskSession.advance(token)`** / `_native.mask_advance`:
  append the chosen token's text to the session's own prefix and return the
  next-step mask at the extended prefix — the same bytes
  `mask_step(handle, previous_prefix + token)` returns, touching only the
  token per step. The session's prefix stays the whole prefix:
  `mask_step(handle, prefix)` rewinds it and advancing from the rewound
  prefix extends that one. On the ctypes path the same entry drives
  `parsanol_mask_advance_into` through one closure per (library, handle,
  thread); an older cdylib raises `ParsanolError` naming the missing export.
- **`mask_step_dispatch` / `mask_advance_dispatch`** (PyO3 module
  functions): `_ffi.mask_step` and `_ffi.mask_advance` are the extension's
  module functions when the compiled binding is loaded — one vectorcall into
  the extension for a `MaskSession` (no Python wrapper frame, no handle-type
  lookup per step); any other handle (the ctypes pointer integer) is handed
  to `_ffi._mask_step_ctypes` / `_ffi._mask_advance_ctypes` unchanged.
- **One wire zero-fill**: the mask wire buffer is
  `PyBytes_FromStringAndSize(NULL, n)` (uninitialised per the C API) and the
  engine zeroes and fills it in place — `PyBytes::new_with` used to zero it
  before the engine did (4 KiB at 32k vocab, 16 KiB at 128k).
- `_mask_into_stepper(handle, key, context, call)` is the caller-buffer
  stepper shared by `mask_step` (`step_into`) and `mask_advance`
  (`advance_into`); `_MASK_ADVANCERS` caches one per (library, handle,
  thread).

## Per-step cost vs prefix length — flat

`benchmarks/pyo3_mask_flat.py --vocab-size 32768 --steps 4000`: a JSON string
document driven one single-byte token at a time (4,000 steps), median wall
per step by prefix-length quartile (µs), compiled binding:

| prefix-length quartile | advance median | whole-prefix `mask_step` median |
|---|---:|---:|
| 0–1000 | 0.67 | 0.88 |
| 1000–2000 | 0.71 | 0.96 |
| 2000–3000 | 0.71 | 1.08 |
| 3000–4000 | 0.71 | 1.29 |

Flat across the 4,000-step generation (the whole-prefix API grows with the
prefix). Before the engine's string-span resume the advance grew 1.1 → 3.3
µs across the same quartiles. Wire identical to the whole-prefix step at 32
sampled steps (every 128th). Host: shared macOS, load 74–180.

## The official cell (compiled binding, candidate source tree)

Calling-thread CPU (`time.thread_time_ns` around the official call
`mask_step(handle, prefix, context=ctx)`, 28-step walk × 30 passes per leg,
interleaved, baseline = the installed 1.8.36.0 wheel):

| vocab | baseline min-of-mins / med-of-meds | candidate min-of-mins / med-of-meds |
|---|---:|---:|
| 32k (5 legs) | 1041 / 1500 ns | **1000 / 1333 ns** |
| 128k (4 legs × 15 passes) | 1333 / 1708 ns | **1166 / 1480 ns** |

Official `constrained_decode_bench.py` (wall, median of 28 steps per leg,
loaded host ~159): 32k 1.50 / 3.00 / 2.21 µs, 128k 2.04 / 1.79 / 2.46 µs
(baseline 1.8.36.0 receipt: 1.58 min 32k, 2.04 min 128k). The ≤ 1.0 / ≤ 1.3
boxes of rs#1168 are not met on this host; the receipt of record is
`parsanol-rs` `benchmarks/published/results/2026-12-30-mask-advance-contract.md`.

## Tests

`tests/test_pyo3_binding.py`: 24 passed, including
`test_the_advance_step_matches_whole_prefix_steps_on_the_compiled_path`
(function and method, str and bytes tokens, multi-char and empty tokens,
rewind through `mask_step` then advance, closed handle),
`test_an_advance_on_a_derived_vocabulary_sizes_the_wire_without_moving_the_prefix`
(vocab=None: the zero-capacity sizing call must not consume the token), and
`test_the_advance_step_matches_on_the_ctypes_path` (ctypes parity, or the
named missing-export error on an older cdylib). The existing compiled-vs-
ctypes wire identity tests are unchanged and green.
