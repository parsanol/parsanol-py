# The language pack: `parsanol.langs`

`parsanol.langs` is the runtime door to a **parsanol language pack** —
the indexed distribution of the parsanol/grammars registry: one
directory holding `index.json` and one packed PARG artifact (`.pargc`,
format v2 / `PARGBIN1`) per language. It answers "which artifact parses
`.py`?" (or `"python"`, or `"py"`), verifies the artifact's checksum,
and hands back a loaded `PargArtifact`.

The pack is built by `tools/pack/build_pack.py` in parsanol/grammars
(see `tools/pack/README.md` there for the schema and the builder).
As of the 2026-12-31 registry it carries 733 lite languages (the
Semalume tokenizers), 556 ANTLR grammars-v4 units (552 with sealed
artifacts) and 12 hand-written deep flavors; the closure maps 125
languages to deep units and 608 are tracked gaps (lite tokenizer only).

## Quick start

```python
import parsanol
from parsanol import langs

# A pack is a directory; give it explicitly or name it in the environment.
art = langs.open("python", pack="/path/to/pack")       # primary artifact
art = langs.open_for_path("src/foo.py", pack="/path/to/pack")
tree = art.parse("x = 1\nprint(x)\n")

for lang in langs.available(pack="/path/to/pack"):     # the index listing
    print(lang["id"], lang["tier"], lang["primary"]["path"])
```

or with the environment variable:

```sh
export PARSANOL_LANGPACK=/path/to/pack
```

```python
art = langs.open("json")          # primary artifact: the deep json flavor
art = langs.open("yaml")          # closure gap: the lite tokenizer
art = langs.open("python", tier="lite")            # the tokenizer explicitly
art = langs.open("python", unit="python_python3")  # a specific deep unit
```

There is no implicit filesystem search: without `pack=` or
`PARSANOL_LANGPACK`, the door raises `NoPackError` naming both.

## The pack directory

```
pack/
  index.json                the index (schema 1.0.0)
  lite/<language>.pargc     one packed Semalume tokenizer per language (733)
  deep/<artifact>.pargc     one packed sealed artifact (552 units + 12 flavors)
```

Each `.pargc` is the engine's packed format v2 (`PARGBIN1`): the same
artifact its JSON form carries, loaded in one digest-verified read; an
entry's grammar decodes at its first parse.

## API

| call | result |
|---|---|
| `available(pack=None)` | the language records from the index (list of dicts) |
| `get(name, pack=None)` | one language record (by id or alias) |
| `open(name, *, tier="auto", unit=None, pack=None)` | `PargArtifact` |
| `open_for_path(path, *, tier="auto", unit=None, pack=None)` | `PargArtifact` |
| `artifact_info(name, *, tier="auto", unit=None, pack=None)` | the index record of the artifact `open` would load |
| `resolve_path(path, pack=None)` | the preferred language id for a path |
| `candidates_for_path(path, pack=None)` | every language id claiming the path, preferred first |
| `pack(pack=None)` | a reusable `LanguagePack` object with the same methods |

`pack=` accepts the pack directory or its `index.json`.

### Selection (`tier` and `unit`)

Each language record carries:

- `lite` — the Semalume tokenizer artifact (always present, all 733
  languages; the highlighting tier);
- `flavor` — the hand-written deep grammar artifact when the language
  has one (json, toml, lua, ini, ladl, pfs, adoc, fluent, mf2, parg,
  smls);
- `deep` — the closure's ANTLR-port units (each with `unit`, `artifact`,
  `path`, `sha256`), e.g. `python` -> `python_python`,
  `python_python2_7_18`, `python_python3`, ...;
- `primary` — the default artifact, chosen by the registry's
  documented cascade: a flavor if the language has one, else the
  highest-evidence deep unit (parser/combined, `accepts_upstream`,
  accepted examples), else the lite tokenizer (a closure gap).

> **`open("python")` is the Python 2.7 grammar.** The primary pick is
> evidence-ranked, not a dialect-version preference: `python_python2_7_18`
> is the only python unit in the closure with accepted upstream examples
> (11 of 25); `python_python3` accepted 0 upstream examples and rejects
> ordinary multi-statement code (`x = 1\nprint(x)\n`), and
> `python_python3_14` accepted 0 of 20. Open the Python 3 grammar
> explicitly with `langs.open("python", unit="python_python3")`; for
> tokenization / highlighting use `langs.open("python", tier="lite")`
> (the Semalume tokenizer). The same holds for `sql`: its primary is
> `sql_informix-sql`, the highest-evidence unit (20 accepted upstream
> examples), while `sql_postgresql` accepted 0 of 20 and
> `sql_sqlite`/`sql_tsql`/`sql_trino` are weaker. Every candidate is
> listed under the language's `deep` records and of course in
> `available()`; select any of them with `unit=`.

`open(name)` with the default `tier="auto"` loads `primary`.
`tier="lite"` loads the tokenizer; `tier="deep"` requires a deep artifact
(`LangPackError` for a closure gap); `tier="flavor"` requires a flavor;
`unit="<unit id or artifact id>"` loads one named deep unit of the
language.

Errors: `LangPackError` (base), `NoPackError`, `UnknownLanguageError`,
`UnknownPathError`, `ArtifactIntegrityError`; all subclass
`LangPackError` except the two lookup errors, which also subclass
`KeyError`.

### Path lookup (`open_for_path`)

`open_for_path(path)` resolves the basename in three tiers:

1. an exact filename literal in the index's `filename_index`
   (`Dockerfile`, `Makefile`, `Pipfile.lock`, `.editorconfig`,
   `SConstruct`);
2. the lowercased extension (`.py`, `.json`, `.yml`, ...) in
   `extension_index` — or the whole lowercased basename when it looks
   like an extension (`.bashrc`-style names);
3. a glob match against the language's manifest `filenames` patterns
   (`*.d.ts`, `*.php[345]`, `Dockerfile.*`, `*Spec.hs`).

Within one tier the index's preference order applies: a closure `deep`
language before a `gap` language, the canonical language before a
`_pygments` duplicate port, an id equal to the claimed name before any
other, then the id. So `foo.js` -> `javascript` (with
`javascript_pygments` as the second candidate), `foo.yaml` -> `yaml`.

### Integrity

`open` / `open_for_path` read the `.pargc` bytes, check their SHA-256
against the index record (`sha256`), require the `PARGBIN1` magic, and
only then load them through `PargArtifact.from_bytes`. A tampered file
raises `ArtifactIntegrityError`; a missing file raises `LangPackError`
naming the rebuild command.

The index itself is cached per resolved path + file mtime + size, so
repeated `open()` calls in one process pay one index decode.

## Editor-facing registry

An editor or LSP client needs three lookups and one loader:

1. **path -> language**: the basename through `filename_index` /
   `extension_index` (or a glob match on `languages[].filenames`).
   `candidates_for_path` gives the ranked alternatives.
2. **language -> artifact**: `languages[<id>]`. For syntax highlighting
   and semantic tokens use `lite` (the Semalume tokenizer plus its
   appearance bindings; `capabilities` on the record says what is
   available — highlighting/diagnostics/recovery). For parsing and
   diagnostics use `primary` (or a specific `deep` unit).
3. **artifact -> bytes -> parse**: read `<pack>/<record.path>`, verify
   its SHA-256 equals `record.sha256`, load the bytes with the wasm
   `PargArtifact` door, and parse against `default_entry` (`"main"` for
   every artifact in this registry).

### The wasm `PargArtifact` loading path

The wasm engine (`@parsanol/wasm`, built from parsanol-rs) exposes the
packed artifact loader:

```js
import { packedArtifactFromBytes, wasmParserFromPackedArtifact } from "@parsanol/wasm";

const bytes = new Uint8Array(fs.readFileSync(`${pack}/deep/python_python2_7_18.pargc`));

// the whole artifact: verifies the packed digest, parses by entry name
const artifact = packedArtifactFromBytes(bytes);
const shape = artifact.parseShape("main", "x = 1\n");

// or a single-entry parser for an editor's hot path
const parser = wasmParserFromPackedArtifact(bytes, "main");
const shape2 = parser.parseShape("x = 1\n");
```

`@parsanol/wasm`'s `packedArtifactFromBytes` wraps
`PargArtifactJs::from_bytes`; `wasmParserFromPackedArtifact` loads one
entry of a packed artifact with the digest verified once. Both take the
raw `.pargc` bytes exactly as the pack stores them. (The JSON door
`new PargArtifactJs(artifactJson)` / `packArtifact(json)` is the same
engine: `packArtifact` produces the same bytes `tools/pack/build_pack.py`
emits.)

The same pack drives the other runtimes directly:

- **Ruby**: `Parsanol::PARG::Artifact.load("pack/deep/json.pargc")`
  detects the packed magic; `Artifact.from_bytes(bytes)` for bytes.
- **Python**: `PargArtifact.from_bytes(bytes)` or `PargArtifact.from_path`
  (or `parsanol.langs`, above).
- **Rust**: `PargArtifact::from_bytes(&bytes)`.

## The index record (what `available()` returns)

Per language: `id`, `title`, `aliases`, `extensions`, `filenames`,
`mimetypes`, `capabilities`, `tier` (the closure status: `deep` or
`gap`), `closure` (`status`, `units`, `duplicate`, and `reason` for a
gap), `primary`, `lite`, `flavor` (or `null`) and `deep`. Each artifact
record carries `path`, `sha256` (the `.pargc` bytes), `artifact_checksum`
(the sealed/compiled envelope's own checksum), `tier` (`lite`, `deep`
or `flavor`), `source`, `source_sha256` and — on `primary`/`flavor` —
`repo_commit`, the registry commit the pack was built from.

Top-level index fields: `kind`, `schema_version`, `provenance` (repo
commit, input digest, compiler and engine versions, partial-build
languages), `counts`, `extension_index`, `filename_index`, `languages`,
`units` (all 556 ledger units with their ledger evidence and artifact
path when packed) and `flavors`.

The reader treats the records as read-only; copy them before mutating.

## Testing

`tests/test_langs.py` runs against a 10-language partial pack fixture
(`tests/fixtures/langpack/`, built by the grammars builder): index
listing, primary selection (flavor, deep unit, closure gap), unit
selection, alias / extension / filename / glob resolution, the
parse-valid / reject-invalid smoke over the primary artifacts of six
languages, tamper detection, and the `PARSANOL_LANGPACK` fallback.
