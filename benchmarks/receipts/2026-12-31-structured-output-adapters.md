# Structured-output adapters — per-step overhead over `mask_advance_into` (2026-12-31)

The three structured-output backend adapters of py#198
(`parsanol.contrib.structured_output`: the vLLM v1
`StructuredOutputBackend`/`StructuredOutputGrammar` shape, the SGLang
`BaseGrammarBackend`/`BaseGrammarObject` shape, the llguidance
`LLInterpreter` shape) measured for the overhead they add per decoding
step over the engine's raw incremental advance (`parsanol_mask_advance_into`,
rs#1168), same process, sessions interleaved across modes so every mode
sees the same load.

## Setup

- **Engine**: `parsanol` 1.8.41 — the vendored `libparsanol` dylib built
  from the pinned engine commit `c7f0e50e` (rs#1207, parsanol-rs#1224) and
  the compiled PyO3 binding (`_ffi._native` present,
  `mask_advance_dispatch`). The local build came from a sibling worktree's
  engine cache under the same pin, not recompiled here; the compiled
  binding predates py#199's cached-wire change, whose wire is
  byte-identical.
- **Host**: shared macOS (Darwin, arm64, Apple M1 Max), heavily loaded by
  parallel agents for the whole session. Load averages at each run's start
  → end are recorded below (**295 → 307** for the 32k run, **226 → 228**
  for the 128k run). Every step's wall time was ~200 µs in every mode: the
  host was preempting continuously. Reported numbers are the calling
  thread's CPU time (`time.thread_time_ns`) — `min` is the least-disturbed
  sample out of 336 (12 sessions × 28 steps) and the honest floor under
  this load; the `median` is the load-dominated figure.
- **Workload**: `tests/fixtures/constrain_json.json` (entry `main`), the
  deterministic vocabulary of `benchmarks/pyo3_mask_bench.py` (256
  single-byte tokens + json-inert fillers; 32k / 128k), 28 steps per
  session. Walk: the mask's own greedy trajectory under that vocabulary
  (lowest allowed non-whitespace token each step — `-0.0000…` on the
  shipped JSON artifact), so every step's token is admitted by the engine's
  mask (what `accept_tokens` requires). The JSON fixture's oracle does not
  admit the DOC prefix's next byte at most DOC prefixes, so the bare
  `mask_step` cell's DOC-prefix walk cannot drive an accepting backend.
- **Per-step call shape** (one fill + one accept, the serving loop):

  | mode | per step |
  |---|---|
  | `raw` | `mask_advance(handle, token_text)` |
  | `vllm` | `fill_bitmask(Bitmask row, 0)` + `accept_tokens("req", [tok])` |
  | `sglang` | `fill_vocab_mask(Bitmask row, 0)` + `accept_token(tok)` |
  | `llguidance` | `unsafe_compute_mask_ptr(ptr, row_bytes)` + `commit_token(tok)` |

  Rows are the pure `Bitmask` (`bytearray` rows, 4 KiB at 32k, 16 KiB at
  128k; the torch int32 tensor variant is below). An untimed lockstep check
  before the timed runs asserts that every adapter's filled row equals
  `mask_step(handle, prefix)` at each of the 28 prefixes.
- **Per-mode overhead of the adapter code**: `fill_only` is the fill leg of
  the step; `accept leg` is the rest (bit check + `mask_advance` +
  prefix/bookkeeping).

## Results — pure `Bitmask` rows (µs/step, calling-thread CPU time)

### 32k vocabulary (load 295–307; 12 sessions × 28 steps)

| mode | cpu min | cpu median | fill-only min | fill-only median | wall min | wall median |
|---|---:|---:|---:|---:|---:|---:|
| raw `mask_advance` | **1.04** | 224.17 | — | — | 1.50 | 234.98 |
| vllm shape | **5.00** | 227.67 | 1.50 | 2.15 | 5.46 | 232.85 |
| sglang shape | **5.08** | 223.73 | 1.50 | 1.92 | 5.50 | 228.48 |
| llguidance shape | **5.33** | 221.60 | 1.62 | 2.00 | 5.75 | 226.88 |

Per-session CPU medians (28 steps each): raw `[219.9, 213.6, 215.1, 252.4,
243.2, 226.7, 215.4, 208.7, 222.8, 219.8, 302.9, 216.4]`; vllm `[249.2,
212.1, 223.9, 247.9, 243.9, 229.7, 242.2, 219.2, 220.1, 210.7, 216.7,
228.9]`; sglang `[210.7, 241.0, 218.2, 210.0, 237.9, 218.2, 220.7, 246.4,
251.9, 219.6, 214.4, 224.8]`; llguidance `[226.8, 216.1, 223.1, 225.1,
211.0, 210.6, 209.9, 213.5, 253.3, 208.9, 208.9, 241.1]`.

### 128k vocabulary (load 226–228; 12 sessions × 28 steps)

| mode | cpu min | cpu median | fill-only min | fill-only median | wall min | wall median |
|---|---:|---:|---:|---:|---:|---:|
| raw `mask_advance` | **1.38** | 220.98 | — | — | 1.75 | 223.96 |
| vllm shape | **6.83** | 236.71 | 2.12 | 4.33 | 7.25 | 243.52 |
| sglang shape | **6.54** | 229.06 | 2.17 | 3.85 | 6.96 | 233.23 |
| llguidance shape | **6.33** | 222.71 | 1.75 | 2.21 | 6.79 | 224.27 |

Per-session CPU medians: raw `[230.3, 209.2, 214.1, 213.2, 208.7, 215.6,
431.5, 216.9, 237.2, 214.8, 213.7, 214.4]`; vllm `[226.0, 221.7, 254.0,
214.4, 475.2, 242.3, 251.2, 223.7, 240.8, 238.1, 246.1, 221.7]`; sglang
`[331.0, 277.4, 249.9, 210.8, 258.9, 222.8, 215.7, 234.5, 224.6, 219.2,
222.2, 225.1]`; llguidance `[247.7, 230.3, 213.1, 212.6, 226.0, 332.6,
220.3, 214.9, 216.3, 243.7, 211.1, 215.5]`.

## Torch int32 tensor rows (32k vocabulary, load 213–218, 8 sessions × 28 steps)

`--bitmask torch`: the row target is a `torch.full((1, words), -1, dtype=torch.int32)`
tensor (torch 2.7.1), the serving stacks' own bitmask type. The llguidance
shape fills a raw ctypes buffer, not a tensor, so it is unchanged from the
pure table.

| mode | cpu min | cpu median | fill-only min | fill-only median | wall min | wall median |
|---|---:|---:|---:|---:|---:|---:|
| raw `mask_advance` | **1.21** | 224.58 | — | — | 1.58 | 232.29 |
| vllm shape (torch row) | **11.08** | 229.98 | 5.29 | 6.27 | 11.42 | 232.58 |
| sglang shape (torch row) | **11.42** | 232.75 | 5.33 | 7.40 | 11.79 | 238.21 |
| llguidance shape (ptr) | **5.29** | 227.04 | 1.50 | 2.00 | 5.71 | 229.52 |

Per-session CPU medians: raw `[226.1, 216.0, 233.9, 214.9, 228.8, 218.0,
257.6, 231.9]`; vllm `[240.8, 348.7, 214.2, 219.7, 235.4, 219.3, 215.7,
222.9]`; sglang `[278.7, 223.8, 279.3, 233.2, 215.2, 221.2, 238.9, 234.5]`;
llguidance `[224.7, 214.5, 213.7, 226.4, 234.6, 238.3, 303.1, 230.3]`.

The torch int32 row costs ~3.8–4.2 µs more per step (min) than the pure
`Bitmask` slice on this loaded host: the row fill is `bytearray` copy +
`torch.frombuffer` + `row.copy_` (zero-copy view of a writable buffer, then
one device-aware copy).

## Compile / lowering (medians, same loaded host)

| step | 32k run | 128k run |
|---|---:|---:|
| regex lowering (`lower_regex("[0-9]+")`) | 511 µs | 367 µs |
| Lark lowering (`start: "a" ("b" | "c")+`) | 252 µs | 246 µs |
| artifact passthrough (`lower_grammar(artifact)`) | 114 µs | 56 µs |
| session open (`mask_open` + first step) | 12.2 ms | 46.5 ms |
| accepting probe (prefix `parse`, stop-id policy) | 46.7 µs med / 16.8 µs min | 43.1 µs med / 16.3 µs min |

The lowering numbers are Python one-off compile costs (the engine's
`mask_open` — 12 ms at 32k, 46 ms at 128k — dominates compile); the
accepting probe is what the stop-token policy costs per step when
`stop_token_ids` are configured: the engine mask ABI has no accepting bit,
so the accepting state is a `PargArtifact.parse` of the decoded prefix
(about one order of magnitude above the engine's own step on this host).

## What the numbers say

- **Adapter floor** (min CPU, load 226–307): raw `mask_advance` 1.04 µs
  (32k) / 1.38 µs (128k); the three adapter step shapes 5.00–5.33 µs
  (32k) and 6.33–6.83 µs (128k) — **~4.0–4.3 µs (32k) / ~5.0–5.5 µs
  (128k) of adapter overhead per step**. That is the fill copy (1.5–2.2 µs
  min: recompute the effective wire + row slice copy of 4 KiB / 16 KiB)
  plus the accept leg (bit check, `mask_advance`, prefix append/encode,
  drain check, bookkeeping). Under this host load even the raw call's min
  is inflated by cache contention; on a quiet host the raw step is ~0.9 µs
  (the 1.8.40 official cell) and the adapter floor is set by the same
  Python copy-and-bookkeeping body.
- **The three shapes cost the same** within noise (a few hundred ns): all
  sit on one `ParsanolMaskSession`; only the row target (Bitmask slice vs
  torch tensor `copy_` vs raw ctypes pointer) differs.
- **Medians are load, not adapter**: every mode reads 220–237 µs/step
  (wall ~224–244 µs) because the host was at load 226–307 and preempted
  every step; the interleaving spreads that load across the modes.
- **Stop ids are the expensive knob**: with `stop_token_ids` set (vLLM
  always passes `all_stop_token_ids`), each step additionally parses the
  prefix for the accepting state (43–47 µs median, 16 µs min here). A
  serving deployment wanting the stop-id policy cheaply needs an engine
  accepting bit (or a cheaper acceptance probe) in the mask ABI — reported
  here as the measured cost, not hidden.
- **Verification**: the adapters' filled rows equal the raw
  `mask_step(handle, prefix)` wire at all 28 prefixes of both runs
  (untimed lockstep check), and `tests/test_structured_output_*.py` passes
  (66 passed, 2 skipped: the real-vLLM and real-SGLang smoke tests skip
  when those libraries are absent; the 4 torch tests ran against torch
  2.7.1, including the real
  `llguidance.torch.fill_next_token_bitmask` against our interpreter and a
  real `llguidance.LLMatcher` mask-parity walk).

## Reproduce

```sh
PYTHONPATH=src python3 benchmarks/structured_output_bench.py \
    --vocab-size 32768 --sessions 12 --bitmask pure
PYTHONPATH=src python3 benchmarks/structured_output_bench.py \
    --vocab-size 131072 --sessions 12 --bitmask pure
PYTHONPATH=src python3 benchmarks/structured_output_bench.py \
    --vocab-size 32768 --sessions 8 --bitmask torch
```

The script prints engine version, lowering medians, accepting-probe timing,
per-mode min/median CPU + wall per step, per-session medians, and the host
load averages at start and end.
