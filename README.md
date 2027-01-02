# parsanol (Python)

Python runtime for **PARG artifacts** — checksummed `parsanol-tree/v2`
envelopes that Ruby, Rust, WebAssembly, TypeScript, and now Python all
parse identically.

The engine is the real one: this package drives `libparsanol` (the
pure-portable C ABI cdylib, the same binary the Ruby ffi tier ships) via
`ctypes`. No second parser, no reimplementation.

```sh
pip install parsanol
```

Each platform wheel **vendors** the cdylib, and the full conformance
suite runs on every wheel platform at build time (the matrix matches
semalume's, 14 wheels):

| platform | tag | proof |
|---|---|---|
| Linux x86_64 (glibc) | manylinux2014 + manylinux_2_17 | full suite inside the glibc 2.17 container |
| Linux i686 (glibc) | manylinux2014 + manylinux_2_17 | full suite inside the glibc 2.17 32-bit container |
| Linux aarch64 (glibc) | manylinux2014 + manylinux_2_17 | full suite inside the glibc 2.17 container on a native arm runner |
| Linux armv7l (glibc) | manylinux2014 + manylinux_2_17 | cross-built against the glibc 2.17 sysroot; C ABI harness under qemu on that sysroot's loader, plus the full suite on armv7 glibc under qemu |
| Linux ppc64le (glibc) | manylinux2014 + manylinux_2_17 | cross-built against the glibc 2.17 sysroot; full suite inside the glibc 2.17 container under qemu |
| Linux s390x (glibc) | manylinux2014 + manylinux_2_17 | big-endian; same proof as ppc64le |
| Linux x86_64 (musl) | musllinux_1_2 | full suite inside the musl container |
| Linux i686 (musl) | musllinux_1_2 | full suite inside the musl 32-bit container |
| Linux aarch64 (musl) | musllinux_1_2 | full suite inside the musl container on a native arm runner |
| Linux armv7l (musl) | musllinux_1_2 | full suite inside the musl container under qemu |
| macOS x86_64 + arm64 | macosx_11_0_universal2 | lipo'd engine; native runners |
| Windows x64 / ARM64 / x86 | win_amd64 / win_arm64 / win32 | full suite, native runner |

riscv64 ships no wheel: it is not in the semalume-matched matrix (the
previous musl-only qemu side lane was dropped).

There is no sdist — the Rust sources are a submodule of the
repository, not of the archive, so a source install could never load
the engine. Point a locally built library at the runtime with
`PARSANOL_CDYLIB=/path/to/libparsanol`.

```python
from parsanol import PargArtifact

artifact = PargArtifact.from_path("demo.artifact.json")  # verifies sha256
tree = artifact.parse("iso 12345", "identifier")         # shaped tree
run = artifact.run_tests()                               # embedded tests replayed
```

On rejection, `parse` raises `ParseFailed` carrying the engine's failure
wire (`offset`, ranked positions, expected set).

### One-call parse + bind, the canonical gate, the writer, and the text export (engine >= 1.8.1/1.8.5)

The engine owns the whole model surface — parse + bind in one call, the
RFC 8785 canonical form of a value map, the reverse writer, and the
normative grammar text — so no runtime ports any of them:

```python
bound = artifact.parse_and_bind("iso 12345", "identifier")  # the attribute map

artifact.canonical_sha256(bound)   # the cross-runtime identity (RFC 8785 JCS)
artifact.canonical_json(bound)     # its canonical JSON text
artifact.render_templates(         # the reverse writer (GetPut)
    bound,
    {"identifier": "ISO {number}"},
)
artifact.export_text("abnf")       # the normative grammar document (>= 1.8.5)
artifact.export_text("ebnf")       #   "abnf" (RFC 5234 + RFC 7405) or
                                   #   "ebnf" (W3C XML notation); a construct
                                   #   no dialect spells raises naming it
```

`parse_and_bind` pairs group instances position-aware and reads wire
leaves exactly; `canonical_*` sort keys by UTF-16 code unit and spell
floats the ECMAScript way (`-0.0` -> `0`) — the same sha every runtime
reproduces. `render_templates` refuses (never silently drops) a value
with no template or a template naming an absent field. Availability
probes: `bind_available()`, `canonical_available()`.

### Packed artifacts (format v2, engine >= 1.7.0)

The JSON artifact is the source of truth. The engine can also carry the
same artifact as bytes: one sha256 over the file, and a load that decodes
only the small envelope -- an entry's grammar decodes at that entry's
first parse. On the largest real artifact (364 KB) the engine's load drops
from 4.44 ms to 0.32 ms; every read is the JSON load's. The gain is larger
in Python, because a JSON load spends nearly all of its time in the Python
canonical verification: on that artifact (process CPU, one development
host) the load drops from 49.7 ms to 0.89 ms, and the load plus a first
parse from 53.0 ms to 6.9 ms.

```python
from parsanol import PargArtifact

# Produce: the engine verifies the JSON artifact with its own JSON load,
# then packs it. Deterministic -- the same artifact, the same bytes.
data = PargArtifact.pack(open("demo.artifact.json").read())

# Load from bytes: the engine verifies the digest over them.
artifact = PargArtifact.from_bytes(data)
assert artifact.is_packed

# Or let the file decide: from_path loads whichever format it is.
artifact = PargArtifact.from_path("demo.artifact.pargc")   # or .json
```

- Only an artifact that passed the engine's JSON verification is ever
  packed, so a packed file's provenance is its JSON's; the canonical
  checksum rides inside (`artifact.checksum`).
- `parse` and `parse_wire` go through the entry's prepared grammar, decoded
  once. `artifact.envelope` is the whole tree, exactly the JSON load's: on a
  packed load it assembles once, on its first read. `artifact.small_envelope`
  is the view a load decodes (no grammar bodies); the accessors -- `entry_names`,
  `checksum`, `edition`, `run_tests`, the bindings -- read that view and never
  assemble the tree. `export`, `generate`, `parse_with_compatibility` and
  `parse_recovering` take the whole artifact.
- `artifact.to_bytes()` answers the bytes a packed load came from; a JSON
  load packs the text it was loaded from (a sealed artifact is verified
  against its exact bytes, so it is the original text that packs).
- `artifact.close()` releases the native handles early (`__del__` does it
  too); the data stays readable, a further parse names the closed state.
- A packed file requires edition 2 -- the engine's own load rule. The
  Python mirror still reads edition-1 JSON artifacts; those cannot pack
  (`PargArtifact.pack` reports the engine's refusal).
- `PargArtifact.from_path("<stem>.json")` prefers the `<stem>.pargc`
  beside it when it exists and is not older than the JSON (equal mtimes
  count -- the bake writes both at once). A stale sibling is skipped: a
  JSON re-baked without packing keeps loading as JSON, and so does a
  sibling that does not open with the packed magic.
- A JSON load verifies through the engine when it is reachable:
  `PargArtifact.pack` is the engine's own JSON load, and it runs in a
  fraction of the pure-Python canonical walk (tens of milliseconds
  become a few). `verify="mirror"` keeps the construction engine-free;
  so does an engine that is absent or refuses the artifact -- the
  mirror walk then verifies (and raises on a genuine mismatch), so a
  load accepts exactly what it accepted before. Edition-1 artifacts,
  which the engine refuses, keep loading through the mirror.
- An older engine (before 1.7.0) keeps every JSON path; `_ffi.packed_available()`
  says whether the loaded library carries the packed ABI.

The format, the C ABI and the measurement:
[parsanol-rs: docs/PACKED-ARTIFACTS.md](https://github.com/parsanol/parsanol-rs/blob/main/docs/PACKED-ARTIFACTS.md).

### The language pack: `parsanol.langs`

The language pack is the indexed distribution of the parsanol/grammars
registry (733 lite languages, 556 ANTLR-port units, 12 hand-written deep
flavors; built by `tools/pack/build_pack.py` there into `index.json` +
one packed `.pargc` per language). `parsanol.langs` opens the right
artifact for a language name or a file path:

```python
import parsanol
from parsanol import langs

art = langs.open("python")                       # primary artifact
art = langs.open_for_path("foo.py")              # .py -> python
art = langs.open("python", tier="lite")          # the Semalume tokenizer
art = langs.open("python", unit="python_python3")  # a specific deep unit
for lang in langs.available():                   # the index listing
    print(lang["id"], lang["tier"], lang["primary"]["path"])
```

The pack directory comes from the `pack=` argument or the
`PARSANOL_LANGPACK` environment variable (the pack directory or its
`index.json`). Artifact bytes are verified against the index SHA-256
before the engine loads them. The selection rules, path lookup
(extension / exact filename / glob), error types and the editor-facing
registry with the wasm `PargArtifact` loading path are documented in
[`docs/LANGPACK.md`](docs/LANGPACK.md).

### The parse call's cost (measured 2026-12-30)

`artifact.parse(text, entry)` returns the engine's shaped tree as Python
objects through the compiled PyO3 binding (`parsanol._native`, abi3-py39,
linked against the pinned engine; the ctypes binding stays the fallback
for an sdist, another engine version, or an explicit library pin). The
call has two halves:

- **the engine** — the C ABI call (the prepared-grammar handle, called on
  the engine's per-thread parser worker): **~4 µs** of calling-thread CPU
  at 1 KB (3.6 µs for the handoff alone, ~2.9 µs of it the engine's own
  1 KB parse work) and **~144 µs** at 100 KB, plus the worker's own parse;
- **the compiled binding** — the shaped-tree JSON wire decoded straight
  into Python objects in Rust (no Python `json` decode, no intermediate
  DOM): **~14 µs of the 18 µs call at 1 KB** (3.5 KB wire; the
  object-construction floor is `pickle.loads` of the same tree at
  ~8.3 µs) and **~5.9 ms of the 6.05 ms call at 100 KB** (1.06 MB wire;
  the floor is ~4.3 ms).

`artifact.parse` at 1 KB: **18.4 µs** min (23.6 µs med under load 49) vs
30.0 µs for the ctypes baseline — Python-side overhead 14.4 µs ≤ 15 µs;
at 100 KB **6.05 ms** vs 9.52 ms (1.6×). The mask cell (`mask_step`, the
official constrained-decoding bench cell) is **1.58 / 2.25 µs per token**
at 32k / 128k vocabulary on the compiled binding (ctypes baseline 2.75 /
5.46 µs/token). Measurements, host load and the decomposition:
[benchmarks/receipts/2026-12-30-pyo3-binding.md](benchmarks/receipts/2026-12-30-pyo3-binding.md).

Before the compiled binding, the flatten was the wall: on the published
1.8.34.0 wheel the ctypes path's flatten (`_json_lite.loads`) was ~21 µs
at 1 KB and ~9.3 ms at 100 KB, and no pure-Python decode variant beat it
(a tuned container layer is within noise, a pure-Python parser is 14×
slower, and the cyclic GC's ~1.4 ms at 100 KB is a process-global side
effect a library cannot take) —
[benchmarks/receipts/2026-12-30-parse-call-floor-1.8.34.md](benchmarks/receipts/2026-12-30-parse-call-floor-1.8.34.md)
and
[benchmarks/receipts/2026-12-27-parse-call-diet.md](benchmarks/receipts/2026-12-27-parse-call-diet.md).

### Incremental sessions and free-threaded CPython (measured 2026-12-30)

`parsanol.VmSession` (engine rs#1155, exposed through the compiled
binding) is an edit-aware bytecode-VM parse session: it keeps the rule-call
memo and arena across calls, so an edit re-parses only the changed region
and returns the shaped tree a fresh parse of the edited text produces
(`stats()["cold"]` reports a fallback cold parse). The shaped-tree pass is
the engine's own incremental `VmSession::normalize` (`NormalizeCache`,
rs#1169; canonical key interning and last-wins sibling merge, rs#1188), so
an edit re-normalizes only the containers whose raw identity changed. On
the 408 KB ISO 10303-11 `geometric_model_schema.exp` with the expressir
grammar the edit's derivation is **3.4 ms against 159 ms for a fresh VM
parse (~47×)** and its shaped-tree pass **0.2 ms against 89 ms**; the
end-to-end call is **15 ms against 257 ms for a fresh VM session (16.8×)
and 0.81 s for the public `parse_shaped` path**, the rest being the O(n)
Python object build (~8 ms). Every tree in a 5-edit sequence equals a
fresh parse. Measurements, host load and the decomposition:
[benchmarks/receipts/2026-12-30-pyo3-followups.md](benchmarks/receipts/2026-12-30-pyo3-followups.md).

On a **free-threaded CPython** (3.14t) the PyO3 module declares
`gil_used = false` (`Py_MOD_GIL_NOT_USED`): importing it leaves the GIL
disabled, and separate parse calls and mask sessions scale across four
threads (**3.07× parse, 3.68× mask** in the receipt). A free-threaded
build has its own ABI: `vendor_engine.sh` stages the version-specific
`_native.cpython-314t-<platform>.so` when it is built with a free-threaded
interpreter, and `ci.yml` has a 3.14t leg. The published abi3 wheels are
built for the GIL ABI and do not load on free-threaded builds — shipping
free-threaded wheels is a separate `wheels.yml` matrix.

On GIL builds the compiled mask step releases the GIL around the engine
work too (parsanol-py#205): separate `MaskSession` handles stepped from
four threads scale **3.1–3.2×** against **1.0×** on the previous binding,
at a per-step cost of **+12 ns** on the cached-wire reuse path (a ~195 ns
step), within run-to-run noise on a changed-wire step, and **+10 ns** on
the incremental `mask_advance`, with the wire byte-identical.
Measurements and the GIL-release tests:
[benchmarks/receipts/2026-01-02-mask-step-gil.md](benchmarks/receipts/2026-01-02-mask-step-gil.md).

## Choosing parsanol as the backend

`parsanol.contrib.structured_output` adapts the engine's mask ABI
(`mask_open` / `mask_step` / `mask_advance_into`, the llguidance wire) to
the three structured-output surfaces serving stacks plug into. The vLLM
and SGLang modules subclass the real interface base class when it imports
and mirror the same shape otherwise; the llguidance module mirrors
`LLInterpreter`'s method surface (llguidance's interpreter is a Rust
extension type). No vLLM, SGLang, llguidance, or torch dependency is
required — the mask math runs on plain Python lists when torch is absent:

| module | mirrors | entry points |
|---|---|---|
| `structured_output.vllm` | vLLM v0.36.0 `vllm/v1/structured_output/backend_types.py` | `ParsanolStructuredOutputBackend` (`compile_grammar`, `validate_request`, `destroy`), `ParsanolStructuredOutputGrammar` (`accept_tokens`, `validate_tokens`, `rollback`, `fill_bitmask`, `is_terminated`, `reset`), `validate_parsanol_grammar(sampling_params)` |
| `structured_output.sglang` | SGLang v1.0.1 `srt/constrained/base_grammar_backend.py` | `ParsanolGrammarBackend` (`dispatch_json` / `dispatch_regex` / `dispatch_ebnf`, cache) → `ParsanolGrammarObject` (`accept_token`, `try_accept_tokens`, `fill_vocab_mask`, `allocate_vocab_mask`, `apply_vocab_mask`, `copy`) |
| `structured_output.llguidance` | llguidance v1.11.0 `LLInterpreter` (`_lib.pyi`) | `ParsanolInterpreter` (`compute_mask`, `compute_mask_into`, `unsafe_compute_mask_ptr`, `commit_token`, `validate_tokens_raw`, `process_prompt`, `deep_copy`, `is_accepting`, `stop_reason`, `has_pending_stop`) |

All three run over one shared `ParsanolMaskSession`: one engine mask
handle per request, the incremental `mask_advance_into` step (flat in the
prefix length), the serving contract's validate / accept / rollback /
reset with a rejected token list leaving the state untouched, and
batch-aware per-request row fills into a `torch.Tensor` (int32 — the
serving stacks' own bitmask type, the one `llguidance.torch` fills), the
pure `Bitmask`, or a list of rows.

```python
from parsanol.contrib.structured_output import (
    Bitmask, ParsanolStructuredOutputBackend, StructuredOutputOptions)

backend = ParsanolStructuredOutputBackend(vocab=[(0, "a"), (1, "b"), (2, "ab")])
grammar = backend.compile_grammar(StructuredOutputOptions.GRAMMAR,
                                  'start: "a" "b"')       # PARG artifact, EBNF, or Lark
mask = Bitmask.allocate(1, 3)                             # a torch int32 tensor works too
grammar.fill_bitmask(mask, 0)                             # bits 0 and 2: "a" and "ab"
assert grammar.accept_tokens("req-1", [0])                # "a"
assert grammar.validate_tokens([1]) == [1]                # "b" continues, unadvanced
assert grammar.accept_tokens("req-1", [1])                # "ab": the grammar terminates
```

### Grammar inputs

The engine's mask oracle runs on a PARG artifact; the adapters accept, and
lower to a checksummed `parsanol-tree/v2` artifact the engine verifies at
`mask_open` exactly like a compiled one:

- **PARG artifacts** (JSON envelopes) — passed through;
- **regex** (the vLLM `REGEX` / SGLang `regex` kind) — a full-match `Re` atom;
- **EBNF / Lark** grammar text (vLLM `GRAMMAR`, SGLang `ebnf`, the
  `LLInterpreter` grammar) — the expression subset PARG's own
  `export("xgrammar")` (EBNF) and `export("llguidance")` (Lark) emit:
  literals, character classes, `/regex/` terminals, groups, alternation,
  `?`/`*`/`+`/`{m,n}`, rule references and recursion. Constructs outside
  the subset (`%import`, `~` ranges, aliases) are refused by name;
- **choices** — an alternation of literals;
- **JSON Schema** — needs the engine's JSON Schema → PARG lowering
  (parsanol-rs#1227); until it lands JSON requests raise
  `UnsupportedGrammarError` naming the issue (SGLang's `dispatch_json`
  returns an `InvalidGrammarObject`), or route through the
  `schema_lowering=` hook.

The vocabulary is the decoded `(token id, text)` list — the same contract
`parsanol.contrib.vllm.ParsanolLogitsProcessor` takes (`vocab=`, or
`n_vocab` / `vocab_size` for the model width); the engine's mask oracle
is text-driven, so an HF or SGLang tokenizer object alone does not carry
the decoded token texts. The oracle is terminal-granular: a token must
complete the PARG terminal it enters (a token may span several terminals)
— the same contract the engine's own logits processor steps.

### Cost

The adapters add a mask-row copy and token bookkeeping to the engine's
incremental advance. Per step against the raw `mask_advance_into` call on
the JSON cell (28-step mask-admitted walk, 256 single-byte + inert filler
vocabulary, pure `Bitmask` rows, host load 226–307): raw **1.04 µs**
(32k) / **1.38 µs** (128k) CPU min, the three adapter shapes **5.00–5.33
µs** (32k) / **6.33–6.83 µs** (128k) CPU min — ~4–5.5 µs of adapter
overhead per step, median deltas inside the host load noise (~220 µs/step
medians at load ~300). With torch int32 tensor rows the row fill adds
~4 µs more. Measurements, host load, the accepting-probe cost of the
stop-id policy and the decomposition:
[benchmarks/receipts/2026-12-31-structured-output-adapters.md](benchmarks/receipts/2026-12-31-structured-output-adapters.md).

### Honest boundaries

- **no forced / jump-forward tokens yet** — the engine mask ABI has no
  forced-token stream, so `commit_token` returns `backtrack=0`,
  `tokens=[sampled_token]` and `enable_ff_tokens` is accepted but unused
  (parsanol-rs#1229);
- **JSON Schema / structural tags** are refused until the engine lowering
  (parsanol-rs#1227) ships, or go through `schema_lowering=`;
- **a regex lowers to one `Re` atom** — with the terminal-granular oracle
  a token must complete the match (e.g. `[0-9]+` advances digit by digit;
  `[0-9]{4}` wants one token holding four digits), until the engine's
  regex-to-PARG lowering lands;
- **stop ids** (`stop_token_ids` / `eos_token_ids` / `eos_token_id`) are
  masked until the prefix parses fully (the accepting state) and allowed
  once it does; accepting a stop token ends the grammar. With stop ids
  configured the accepting check parses the prefix per step (the engine
  mask ABI carries no accepting bit); with none, a grammar whose mask
  drains at an accepting prefix terminates there;
- **the vocabulary is supplied by the caller** (decoded token texts), not
  extracted from a tokenizer object.

## Releases

parsanol is one product on **four runtimes**: **rs** (crates.io +
release binaries), **ruby** (rubygems), **python**
(PyPI, this package), and **typescript** (npm, `parsanol` — the
wasm-backed runtime, the wasm build included in `parsanol/browser`). **Every engine update releases all four
together**; a release that ships some runtimes and not the rest is
incomplete.

## Status and honest boundaries (v0.1)

| Capability | State |
|---|---|
| Artifact load + sha256 verification | **works** — the canonical-form port is byte-exact against the reference compiler (all 39 corpus checksums verify) |
| Native parse (shaped tree, slice wire) | **works** |
| Packed artifacts (format v2): `pack`, `from_bytes`, `from_path` on either format | **works** (engine >= 1.7.0) |
| Failure wire | **works** — carries the structured diagnostic (code, offset, line, column, expected, rule_path, message, severity; rs#1010) |
| Embedded tests: accept / reject / capture | **works** — all 155 corpus cases replay with zero failures |
| Embedded tests: example / shape | **works** — the bindings/flattening port landed ([ticket 0003](docs/tickets/0003-bindings-and-flattening.md)) |
| `parse_recovering` | **works** — the recovery envelope through the C ABI (engine >= 0.18.19) |
| `schema_version` validation | **works** — absent/null legacy accepted; present must be MAJOR.MINOR.PATCH with major 1 (rs#1007), else `SchemaVersionError` |
| State atoms / Unicode boundaries | **works** — the engine's portable state atoms and Unicode classes/word boundaries/lookbehind |
| Incremental sessions | **works** — `parsanol.VmSession` (the compiled binding's engine rs#1155 bytecode-VM session): an edit re-parses the changed region and matches a fresh parse; the shaped-tree pass is the engine's incremental `VmSession::normalize` (rs#1169 `NormalizeCache`; rs#1188 canonical keys, last-wins sibling merge) |
| Free-threaded CPython (3.14t) | **works when built against the free-threaded interpreter** — `Py_MOD_GIL_NOT_USED` declared; parse and mask sessions scale across threads (receipt above). Published abi3 wheels remain GIL-ABI (free-threaded wheels are a separate matrix) |
| Wheels on PyPI | **published** — platform wheels with the vendored cdylib; a post-publish audit replays the corpus through the wheel installed from PyPI ([ticket 0001](docs/tickets/0001-packaging.md)) |

## Development

```sh
cargo build -p parsanol-ffi --release          # in parsanol-rs
export PARSANOL_CDYLIB=$RS/target/release/libparsanol.dylib
ln -s ../parsanol-rs/corpus corpus             # for the corpus gate
python3 -m pip install -e . pytest
python3 -m pytest tests -q
```

The corpus gate (`tests/test_corpus.py`) pins the size: 155 cases,
zero skips — when it moves, this repo moves with it deliberately.

## Explicit native libraries

`PargArtifact.from_path(path, library_path="/absolute/path/to/library")` uses
an independent native context. It never changes the process environment or
the default runtime, and an invalid explicit path never falls back to another
library. The library loads lazily on the first native operation.

To share one engine between artifacts, create `NativeContext(library_path)`
and pass `native_context=context` to their constructors or `from_path`. Each
context binds its own parse, error, recovery and free functions; every owned
result is freed through the context that created it, including read failures.
`context.engine_version()` identifies that engine. Pass either `library_path`
or `native_context`. Existing constructors and module-level functions keep
their default lookup and singleton behavior.
