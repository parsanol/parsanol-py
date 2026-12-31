"""PargArtifact: checksum-verified artifact load and native parsing."""

from __future__ import annotations

import os

from . import _ffi
from .bindings import Bindings, canonical
from .canonical import normalize_edition, verify_checksum
from ._json_lite import dumps, loads

# The explicit envelope schema version (rs#1007 / ruby#650): absent or
# null is a legacy artifact (accepted); present must be a
# major.minor.patch string whose major this runtime loads.
SUPPORTED_SCHEMA_MAJOR = 1


def _schema_major(schema_version) -> int | None:
    """The major part of a MAJOR.MINOR.PATCH string, or None when malformed.

    A plain string split, not a regex: `re` is imported by nothing else on
    the package import path, and its import chain (enum/functools/
    sre_compile/...) was the heaviest stdlib cost on the artifact-load lane
    (~3 ms CPU on the shared receipt host, rs#1216). `str.isdecimal`
    matches `\\d`'s Unicode decimal digits; `int()` parses them as the
    regex path did.
    """
    if not isinstance(schema_version, str):
        return None
    parts = schema_version.split(".")
    if len(parts) != 3 or not all(part.isdecimal() for part in parts):
        return None
    return int(parts[0])


class SchemaVersionError(ValueError):
    """The artifact declares a schema_version this runtime cannot load."""


def validate_schema_version(schema_version) -> None:
    """Reject an artifact schema_version this runtime does not load.

    Mirrors the engine's check (rs#1007) and the Ruby loader: absent or
    null is a legacy artifact, a string must be MAJOR.MINOR.PATCH, and
    the major must match what this runtime implements.
    """
    if schema_version is None:
        return
    major = _schema_major(schema_version)
    if major is None:
        raise SchemaVersionError(
            f"artifact schema_version {schema_version!r} is malformed "
            f"(want MAJOR.MINOR.PATCH; this runtime supports "
            f"{SUPPORTED_SCHEMA_MAJOR}.x.y)"
        )
    if major != SUPPORTED_SCHEMA_MAJOR:
        raise SchemaVersionError(
            f"artifact schema_version {schema_version!r} is not supported "
            f"by this runtime (supports {SUPPORTED_SCHEMA_MAJOR}.x.y) — "
            "upgrade parsanol or recompile the grammar"
        )


def __getattr__(name: str):
    # `TestRun` lives in its own module: importing it here would import
    # `dataclasses` (and through it `inspect`) on every package import —
    # +2.3 MB RSS on the load leg, for a class only `run_tests` builds.
    # Resolves lazily (PEP 562), like the package's `__version__`.
    if name == "TestRun":
        from .test_run import TestRun
        return TestRun
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def apply_bindings(artifact: "PargArtifact", entry: str, shape) -> dict:
    """Apply an entry's bindings to a shaped tree (the `example` layer)."""
    # The bindings read the envelope's data members, all of them in the
    # small envelope: a packed load stays lazy here.
    return Bindings(artifact.small_envelope, entry).apply(shape)


class ParseFailed(Exception):
    """The input was rejected; `wire` carries the failure wire."""

    def __init__(self, wire: dict):
        self.wire = wire
        offset = wire.get("offset")
        expected = wire.get("expected") or []
        what = ", ".join(expected[:4]) if expected else "no further input"
        super().__init__(f"Failed to match at offset {offset}: expected {what}")


class PargArtifact:
    """A loaded parsanol-tree/v2 artifact: the JSON text, or the same
    artifact packed (format v2, `from_bytes`).

    A JSON load verifies the sha256 checksum and fails loudly on
    mismatch — never silently mis-parses. By default (`verify="auto"`)
    the ENGINE verifies when it is reachable: `pack` runs the engine's
    own JSON load in a few milliseconds, where the pure-Python canonical
    mirror costs tens. When no engine is reachable — or the engine
    refuses an artifact the mirror reads — the mirror
    (`canonical.verify_checksum`) verifies; `verify="mirror"` keeps the
    construction engine-free.

    A packed load hands the bytes to the engine (>= 1.7.0), which
    verifies one sha256 over them — only an artifact that passed its JSON
    verification is ever packed — and decodes only the small envelope; an
    entry's grammar decodes at that entry's first parse. Every other
    read is the same on both: the same envelope members, the same trees,
    the same bindings and embedded tests.
    """

    def __init__(self, envelope_text: str, *, library_path: str | Path | None = None,
                 native_context: _ffi.NativeContext | None = None,
                 verify: str = "auto"):
        self._text = envelope_text
        envelope = loads(envelope_text)
        if not self._engine_verified(envelope_text, library_path, native_context, verify):
            verify_checksum(envelope)
        context = self._resolve_context(library_path, native_context)
        self._adopt(envelope, context)

    @staticmethod
    def _engine_verified(envelope_text: str, library_path: str | Path | None,
                         native_context: _ffi.NativeContext | None, verify: str) -> bool:
        """Verify a JSON artifact through the engine when one is reachable.

        `pack` runs the engine's own JSON load -- every tier, byte or
        canonical -- in a few milliseconds, where the pure-Python
        canonical walk costs tens on a real artifact. Returns False when
        verification must fall back to the Python mirror: `verify` asks
        for it, no engine is reachable, or the engine refused an
        artifact the mirror reads (an edition this runtime still loads,
        for one). A tampered artifact raises either way: the fallback is
        the mirror walk, which rejects it.
        """
        if verify == "mirror":
            return False
        if verify != "auto":
            raise ValueError("verify must be 'auto' or 'mirror'")
        try:
            PargArtifact.pack(envelope_text, library_path=library_path,
                              native_context=native_context)
            return True
        except Exception:  # no engine, or an artifact the engine refuses
            return False

    @staticmethod
    def _resolve_context(library_path: str | Path | None,
                         native_context: _ffi.NativeContext | None):
        if library_path is not None and native_context is not None:
            raise ValueError("pass library_path or native_context, not both")
        if native_context is not None and not isinstance(native_context, _ffi.NativeContext):
            raise TypeError("native_context must be a NativeContext")
        return (native_context if native_context is not None else
                _ffi.NativeContext(library_path) if library_path is not None else _ffi)

    def _adopt(self, envelope: dict, context, *, packed_handle: int | None = None) -> None:
        validate_schema_version(envelope.get("schema_version"))
        level = normalize_edition(envelope.get("edition"))
        if level is None:
            raise ValueError(
                "artifact declares an edition this runtime does not know: "
                f"{envelope.get('edition')!r}"
            )
        self.edition_level = level
        # The tree a load decodes: the whole envelope of a JSON load, the
        # small one of a packed load (the grammar bodies stay in the
        # file's blocks until a whole-envelope read assembles the tree).
        # The envelope is read-only from here on: a caller that edits it
        # constructs a new artifact.
        self._envelope = envelope
        self._whole: dict | None = None
        # The per-entry grammar wire, serialized on first use.
        self._grammar_wire: dict[str, str] = {}
        entries = envelope.get("entries") or {}
        default = envelope.get("default_entry")
        if default is None and entries:
            default = sorted(entries)[0]
        self.default_entry: str | None = default
        self.native_context = None if context is _ffi else context
        self._native = context
        # A packed artifact (format v2): the engine holds the verified
        # bytes; an entry's grammar decodes into a handle on first parse.
        self._packed = packed_handle is not None
        self._packed_handle = packed_handle
        self._packed_entries: dict[str, int] = {}
        self._packed_source: bytes | None = None
        # The compiled binding's own handle over this packed artifact's
        # bytes, built lazily on the first parse (parsanol-py#177).
        self._native_view = None
        self._native_unavailable = False
        self._bind_handle: int | None = None
        self._bind_entries: dict[str, int] = {}
        self._bind_handle_unavailable: bool = False

    def _require_open(self) -> None:
        if self._packed_handle is None:
            raise _ffi.ParsanolError(
                "packed artifact closed: its native handles were released (close())"
            )

    @classmethod
    def from_bytes(cls, data: bytes, *, library_path: str | Path | None = None,
                   native_context: _ffi.NativeContext | None = None) -> "PargArtifact":
        """Load a PACKED artifact (format v2; engine >= 1.7.0).

        The engine verifies one sha256 over `data` and the envelope
        checks, and decodes only the small envelope; the result reads
        exactly like the JSON load of the artifact it was packed from.
        `envelope` is the whole tree -- it assembles once, on its first
        read -- and `small_envelope` is the view that never assembles it.
        `PargArtifact.pack` produces the bytes. Construction loads the
        engine. Raises ValueError when the data does not open with the
        packed magic, ParsanolError when the engine refuses the file.
        """
        if not bytes(data[:len(_ffi.PACKED_MAGIC)]).startswith(_ffi.PACKED_MAGIC):
            raise ValueError(
                "not a packed artifact: the data does not open with the PARGBIN1 magic "
                "(JSON text loads through PargArtifact(text) or from_path)"
            )
        context = cls._resolve_context(library_path, native_context)
        handle = context.load_packed(bytes(data))
        try:
            envelope = loads(context.packed_envelope_json(handle))
            artifact = cls.__new__(cls)
            artifact._text = None
            artifact._adopt(envelope, context, packed_handle=handle)
            artifact._packed_source = bytes(data)
        except Exception:
            context.packed_artifact_free(handle)
            raise
        return artifact

    @classmethod
    def from_path(cls, path: str | Path, *, library_path: str | Path | None = None,
                  native_context: _ffi.NativeContext | None = None) -> "PargArtifact":
        """Load `<path>`: a packed artifact (it opens with the PARGBIN1
        magic) loads from its bytes; anything else is JSON text. When
        `<path>` is a `.json` and a `<stem>.pargc` sits beside it that is
        not older than the JSON, the packed file is what loads: a packed
        load is a fraction of the JSON load's cost. A stale sibling -- a
        JSON re-baked without packing -- is skipped, and so is a sibling
        that does not open with the packed magic.

        Path handling is plain `os` on purpose: `pathlib` costs ~2-3 ms
        of CPU on a cold load leg (and its import was deferred here too).
        """
        source = os.fspath(path)
        if isinstance(source, bytes):
            source = os.fsdecode(source)
        with open(source, "rb") as handle:
            data = handle.read()
        if data.startswith(_ffi.PACKED_MAGIC):
            return cls.from_bytes(data, library_path=library_path,
                                  native_context=native_context)
        name = os.path.basename(source)
        suffix = os.path.splitext(name)[1]
        if suffix.lower() == ".json":
            sibling = source[:-len(suffix)] + ".pargc"
            packed = b""
            try:
                if (os.path.isfile(sibling)
                        and os.stat(sibling).st_mtime >= os.stat(source).st_mtime):
                    with open(sibling, "rb") as handle:
                        packed = handle.read()
            except OSError:
                packed = b""
            if packed.startswith(_ffi.PACKED_MAGIC):
                return cls.from_bytes(packed, library_path=library_path,
                                      native_context=native_context)
        return cls(data.decode("utf-8"), library_path=library_path,
                   native_context=native_context)

    @classmethod
    def pack(cls, envelope_text: str, *, library_path: str | Path | None = None,
             native_context: _ffi.NativeContext | None = None) -> bytes:
        """Verify a JSON artifact with the engine's own JSON load, then
        pack it (format v2). Deterministic: the same artifact packs to
        the same bytes. Requires engine >= 1.7.0 (`packed_available`)."""
        return cls._resolve_context(library_path, native_context).pack_artifact(envelope_text)

    @property
    def is_packed(self) -> bool:
        """Whether this artifact was loaded from packed bytes."""
        return self._packed

    @property
    def envelope(self) -> dict:
        """The whole envelope, exactly as a JSON load holds it. On a
        packed load it assembles once, here: the first read pays the
        grammar bodies' decode. `small_envelope` never does, and the
        accessors read that view."""
        if self._packed:
            self._envelope_text()
            return self._whole
        return self._envelope

    @property
    def small_envelope(self) -> dict:
        """The envelope a load decodes: without the grammar bodies on a
        packed load, the whole envelope otherwise."""
        return self._envelope

    @property
    def envelope_text(self) -> str:
        """The whole envelope as JSON text (assembled on first read on a
        packed load)."""
        return self._envelope_text()

    def to_bytes(self) -> bytes:
        """This verified artifact as packed bytes (format v2).

        A packed load answers with the bytes it came from (packing is
        deterministic). A JSON load packs the text it was loaded from:
        a SEALED artifact is verified against its exact bytes, so a
        re-serialization of its tree would not verify -- the original
        text is what packs.
        """
        if self._packed_source is not None:
            return self._packed_source
        return self._native.pack_artifact(self.envelope_text)

    def close(self) -> None:
        """Release any native artifact handles held by this artifact.
        Safe to call more than once."""
        handle, self._packed_handle = self._packed_handle, None
        bind_handle, self._bind_handle = self._bind_handle, None
        entries, self._packed_entries = self._packed_entries, {}
        self._native_view = None
        native = self._native
        if handle is not None:
            for prepared in entries.values():
                native.packed_entry_free(prepared)
            native.packed_artifact_free(handle)
        if bind_handle is not None:
            bind_entries, self._bind_entries = self._bind_entries, {}
            for prepared in bind_entries.values():
                native.packed_entry_free(prepared)
            native.packed_artifact_free(bind_handle)

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown may have torn the library down
            pass

    def _envelope_text(self) -> str:
        """The whole envelope as JSON text. A packed artifact materializes
        it once, here (export, generation and the compatibility and
        recovery one-shots take the whole artifact)."""
        if self._text is None:
            self._require_open()
            text = self._native.packed_envelope_json(self._packed_handle, whole=True)
            # Decode before publishing either: the whole tree, exactly as
            # a JSON load holds it.
            self._whole = loads(text)
            self._text = text
        return self._text

    def _packed_native_view(self):
        """The compiled binding's handle over this packed artifact's bytes
        (`_ffi._native.PackedArtifact`: the engine's own packed load +
        entry prepare), built lazily on the first parse; None for a JSON artifact
        (its grammar wire routes through `_ffi.parse_shaped`), when the
        extension is absent, not serving this artifact's engine, or when
        the engine refuses the bytes -- the ctypes path then runs."""
        if not self.is_packed:
            return None
        self._require_open()
        if _ffi._native is None or self._native_unavailable:
            return None
        if self._native_view is not None:
            return self._native_view
        if self._native is _ffi:
            ready = _ffi._native_ready(None)
        elif isinstance(self._native, _ffi.NativeContext):
            ready = _ffi._native_ready(self._native)
        else:
            ready = False
        if not ready or self._packed_source is None:
            return None
        try:
            self._native_view = _ffi._native.PackedArtifact.from_bytes(self._packed_source)
        except _ffi.ParsanolError:
            self._native_unavailable = True
            return None
        return self._native_view

    def _prepared_entry(self, entry: str | None) -> int:
        """A packed artifact's entry as a prepared-grammar handle: the
        entry's grammar decodes on the first parse that names it."""
        self._require_open()
        name, _ = self._entry(entry)
        handle = self._packed_entries.get(name)
        if handle is None:
            handle = self._native.packed_entry_handle(self._packed_handle, name)
            self._packed_entries[name] = handle
        return handle

    # -- structure ---------------------------------------------------------

    @property
    def checksum(self) -> str | None:
        return self._envelope.get("checksum")

    @property
    def semantics_hash(self) -> str | None:
        """The semantics hash (ruby#377): stable across re-bakes by a
        newer compiler when the grammar is unchanged. None on artifacts
        baked before the field existed."""
        return self._envelope.get("semantics_hash")

    @property
    def edition(self) -> int:
        """The normalized edition level (1 = legacy shapes, 2 = named
        trees). Legacy spellings — "v1" / "v2" / "classic" / "1" / "2"
        — and an absent field normalize here; unknown values are
        rejected at load."""
        return self.edition_level

    def entry_names(self) -> list[str]:
        return sorted(self._envelope.get("entries") or {})

    def _entry(self, entry: str | None) -> tuple[str, dict]:
        entries = self._envelope.get("entries") or {}
        name = entry or self.default_entry
        if name is None or name not in entries:
            raise KeyError(f"unknown entry {name!r}")
        return name, entries[name]

    def _grammar_json(self, entry: str | None) -> str:
        """The entry's portable grammar wire, serialized once per entry.

        Every parse used to re-serialize it: on a 76 KB grammar that
        `json.dumps` was the whole call (14 ms of a 14 ms parse, with
        the FFI crossing at 1.2 us). The wire is only a transport
        encoding, so the cached text is the same string every time.
        """
        cached = self._grammar_wire.get(entry)
        if cached is not None:
            return cached
        if self.is_packed:
            self._envelope_text()  # the bodies live outside the small envelope
        name, _ = self._entry(entry)
        cached = self._grammar_wire.get(name)
        if cached is not None:
            return cached
        tree = self._whole if self.is_packed else self._envelope
        grammar = tree["entries"][name].get("grammar")
        if grammar is None:
            raise KeyError(f"entry {entry!r} has no portable grammar")
        wire = dumps(grammar, separators=(",", ":"), sort_keys=True)
        self._grammar_wire[name] = wire
        return wire

    # -- parsing -----------------------------------------------------------

    def parse(self, input_text: str, entry: str | None = None):
        """Shaped tree (Python objects) or raises ParseFailed."""
        if self._packed:
            view = self._packed_native_view()
            if view is not None and type(input_text) is str:
                name, _ = self._entry(entry)
                shaped = view.parse_shape(name, input_text)
                if shaped is not None:
                    return shaped
                raise ParseFailed(self._native.failure_wire_prepared(
                    self._prepared_entry(entry), input_text))
            handle = self._prepared_entry(entry)
            shaped = self._native.parse_shaped_prepared(handle, input_text)
            if shaped is None:
                raise ParseFailed(self._native.failure_wire_prepared(handle, input_text))
            return shaped
        grammar_json = self._grammar_wire.get(entry)
        if grammar_json is None:
            grammar_json = self._grammar_json(entry)
        direct = _ffi._native
        if (self._native is _ffi and direct is not None
                and type(input_text) is str and type(grammar_json) is str):
            # The same gate as `_ffi.parse_shaped` (default context, linked
            # engine matching the loaded library): call the extension's
            # `parse_shaped` without the wrapper frame on the hot path.
            version = _ffi._version
            if version is None:
                _ffi.load()
                version = _ffi._version
            native_version = _ffi._NATIVE_ENGINE_VERSION
            if native_version is None:
                native_version = _ffi._native_engine_version()
            if version == native_version:
                try:
                    shaped = direct.parse_shaped(grammar_json, input_text)
                except direct.NativeError as error:
                    raise _ffi.ParsanolError(str(error)) from None
            else:
                shaped = self._native.parse_shaped(grammar_json, input_text)
        else:
            shaped = self._native.parse_shaped(grammar_json, input_text)
        if shaped is None:
            raise ParseFailed(self._native.failure_wire(grammar_json, input_text))
        return shaped

    def parse_with_compatibility(self, input_text: str, entry: str | None = None, *,
                                 compatibility: str):
        """Explicit strict/Parslet shape; existing parse() remains strict.

        Parslet mode selects legacy memo ordering and causal rejected-subtree
        diagnostics, without fabricating recovery captures. Uses the loaded
        native artifact handle when available (engine >= 1.8.6), skipping
        per-call envelope re-decode.
        """
        resolved, _ = self._entry(entry)
        handle = (
            self._artifact_bind_handle()
            if hasattr(self._native.load(), "parsanol_parg_artifact_parse_with_compatibility")
            else None
        )
        if handle is not None:
            result = self._native.artifact_parse_with_compatibility(
                handle, resolved, input_text, compatibility)
        else:
            result = self._native.parse_with_compatibility(
                self._envelope_text(), resolved, input_text, compatibility)
        if not result["ok"]:
            if result["error"].get("category") in ("recursion_limit", "call_depth_limit"):
                raise _ffi.NativeResourceError(result["error"])
            raise ParseFailed(result["error"])
        return result["shape"]

    def parse_wire(self, input_text: str, entry: str | None = None) -> dict:
        """The failure wire for a rejected input (no exception)."""
        if self.is_packed:
            return self._native.failure_wire_prepared(self._prepared_entry(entry), input_text)
        prepared = self._bind_prepared_entry(entry)
        if prepared is not None:
            return self._native.failure_wire_prepared(prepared, input_text)
        return self._native.failure_wire(self._grammar_json(entry), input_text)

    def recovery_supported(self) -> bool:
        """Whether the loaded engine exports the recovery ABI."""
        return self._native.recovery_available()

    def parse_recovering(self, input_text: str, entry: str | None = None) -> dict:
        """Best-effort recovery (never raises): `{ok: true, shape}` on
        success; `{ok: false, partial, error, resyncs, captures,
        consumed_upto}` on failure — the same envelope every other runtime
        returns, declared resync spans included. The envelope is
        checksum-verified engine-side. Requires parsanol >= 0.18.19. Uses
        the loaded native artifact handle when available (engine >= 1.8.6),
        skipping per-call envelope re-decode."""
        name, _ = self._entry(entry)  # entry validation before the FFI call
        handle = (
            self._artifact_bind_handle()
            if hasattr(self._native.load(), "parsanol_parg_artifact_parse_recovering")
            else None
        )
        if handle is not None:
            return self._native.artifact_parse_recovering(handle, name, input_text)
        return self._native.parse_recovering(self._envelope_text(), name, input_text)

    # -- constrained-decoding export ------------------------------------------

    def export(self, target: str, recovery: bool = False) -> str:
        """Lower the artifact to a constrained-decoder grammar form.

        target: "xgrammar" (EBNF `name ::= body`) or "llguidance"
        (Lark `name: body`, `start:` prologue); recovery lowers each
        declared resync pattern as an escape alternative at the
        repetition spine. Rust is the authoritative lowering — the
        Python runtime inherits it through the C ABI; an unsupported
        construct or a recursive grammar raises ParsanolError naming
        the construct. Requires parsanol >= 0.20.16 (check
        export_available()).
        """
        return _ffi.export_grammar(self._envelope_text(), target, recovery)

    # -- generation (rs#459 slice 2) -----------------------------------------

    def generate(self, variant: str, bound: dict) -> str:
        """Emit a render variant against a bound attribute map — the
        graduated generation path ("parse in reverse"). `bound` is the
        flat string-keyed map (what apply_bindings produces; fields
        whose values are not String/Number/Bool emit nothing, matching
        every engine's interpreter). Rust is the authoritative
        lowering — the Python runtime inherits it through the C ABI.
        Requires parsanol >= 0.20.19 (check generate_available()).
        """
        return _ffi.generate_grammar(self._envelope_text(), variant, dumps(bound))

    # -- bindings through the engine (rs#911) ----------------------------------

    def _artifact_bind_handle(self) -> int | None:
        """A native artifact handle for handle-based parse_and_bind: reuses
        the packed handle directly on packed loads, or packs and loads once
        on JSON loads so repeated calls skip per-call envelope decode."""
        if not self._native.artifact_parse_and_bind_available():
            return None
        if self.is_packed:
            self._require_open()
            return self._packed_handle
        if self._bind_handle is not None:
            return self._bind_handle
        if self._bind_handle_unavailable or not self._native.packed_available():
            return None
        try:
            packed = self._native.pack_artifact(self._envelope_text())
            self._bind_handle = self._native.load_packed(packed)
        except _ffi.ParsanolError:
            self._bind_handle_unavailable = True
            return None
        return self._bind_handle

    def _bind_prepared_entry(self, entry: str | None) -> int | None:
        """A prepared-grammar handle from the artifact handle (rs#1010): the
        artifact knows its source, so its failure wire carries rule_path."""""
        handle = self._artifact_bind_handle()
        if handle is None:
            return None
        name, _ = self._entry(entry)
        prepared = self._bind_entries.get(name)
        if prepared is None:
            prepared = self._native.packed_entry_handle(handle, name)
            self._bind_entries[name] = prepared
        return prepared

    def parse_and_bind(self, input_text: str, entry: str | None = None) -> dict:
        """Parse + apply the entry's bindings in ONE engine call — the
        door lutaml's GrammarLens (and every consumer of the bound
        attribute map) uses. Uses the loaded native artifact handle when
        available (~20x faster on large artifacts, avoiding per-call
        envelope re-decode and whole-envelope materialization on packed
        loads). Requires parsanol >= 1.8.0 (check bind_available()).
        """
        name, _resolved = self._entry(entry)
        handle = self._artifact_bind_handle()
        if handle is not None:
            return self._native.artifact_parse_and_bind(handle, name, input_text)
        return self._native.parse_and_bind(self._envelope_text(), name, input_text)

    def bind_available(self) -> bool:
        """Whether the loaded engine exports the one-call parse+bind ABI."""
        return hasattr(self._native.load(), "parsanol_parg_parse_and_bind")

    # -- the canonical gate and the reverse writer (rs#915) ---------------------

    def canonical_available(self) -> bool:
        """Whether the loaded engine exports the RFC 8785 canonical gate
        and the reverse writer."""
        return self._native.canonical_available()

    def canonical_json(self, value) -> str:
        """RFC 8785 (JCS) canonical JSON of a value tree — the engine's
        own canonicalizer (UTF-16 key order, ECMAScript float
        spelling). Requires parsanol >= 1.8.1."""
        return self._native.canonical_json(dumps(value, ensure_ascii=False))

    def canonical_sha256(self, value) -> str:
        """The lowercase hex sha256 of canonical_json(value) — the
        cross-runtime identity every runtime reproduces for the same
        value map."""
        return self._native.canonical_sha256(dumps(value, ensure_ascii=False))

    def render_templates(self, values: dict, templates: dict) -> str:
        """Render a value map through emission templates keyed by its
        attributes, in the map's own order — the reverse writer. A
        value with no template, or a template naming an absent field,
        raises rather than dropping it."""
        return self._native.render_templates(
            dumps(values, ensure_ascii=False),
            dumps(templates, ensure_ascii=False),
        )

    # -- the normative text export (parsanol-rs#902) --------------------------

    def export_text(self, format: str) -> str:
        """Render the artifact as normative grammar text: `format` is
        "abnf" (RFC 5234 with RFC 7405 %i/%s strings) or "ebnf" (the W3C
        XML notation) — the document published beside the artifact,
        carrying its "##" doc comments and a header pinning the artifact
        checksum. A pure function of the envelope: the same artifact bytes
        render byte-identical text, a packed load included. Rust is the
        authoritative rendering — the Python runtime inherits it through
        the C ABI; a construct no dialect spells raises ParsanolError
        naming it, never silently dropped.
        """
        if format not in ("abnf", "ebnf"):
            raise ValueError("format must be 'abnf' or 'ebnf'")
        return _ffi.export_text(self._envelope_text(), format)

    # -- embedded tests ------------------------------------------------------

    def run_tests(self, entry: str | None = None) -> TestRun:
        """Replay the artifact's embedded tests through the native engine.

        Phases: accept / reject / capture (grammar layer) / example
        (bindings layer) / shape (whole-tree layer) — the same five the
        Ruby and Rust runners evaluate.
        """
        from .test_run import TestRun

        name, _resolved = self._entry(entry)
        failures: list[str] = []
        skipped: list[str] = []
        total = 0
        for test in self._envelope.get("tests") or []:
            test_entry = test.get("entry") or name
            if test_entry != name:
                continue
            total += 1
            kind = test.get("kind")
            text = test.get("input") or ""
            label = f"{kind} {text!r}"
            if kind not in ("accept", "reject", "capture", "example", "shape"):
                skipped.append(f"{label}: {kind} not in the Python scope")
                continue
            try:
                tree = self.parse(text, name)
            except ParseFailed:
                if kind != "reject":
                    failures.append(f"{label}: expected a match, engine rejected")
                continue
            if kind == "reject":
                failures.append(f"{label}: expected rejection, engine matched")
                continue

            reduced = reduce_slices(tree)
            if kind == "capture":
                problems = _check_capture(reduced, test.get("expect") or {})
                failures.extend(f"{label}: {problem}" for problem in problems)
            elif kind == "example":
                problems = _check_example(self, name, reduced, test.get("expect") or {})
                failures.extend(f"{label}: {problem}" for problem in problems)
            elif kind == "shape":
                if canonical(reduced) != canonical(test.get("expect")):
                    failures.append(
                        f"{label}: shape mismatch: expected {test.get('expect')!r}, "
                        f"got {reduced!r}"
                    )
        return TestRun(total=total, failures=failures, skipped=skipped)


def _check_example(artifact: "PargArtifact", entry: str, reduced, expect: dict) -> list[str]:
    if not isinstance(expect, dict):
        return [f"example expectations must be an object, got {expect!r}"]
    try:
        bound = apply_bindings(artifact, entry, reduced)
    except Exception as error:  # bindings errors are test failures
        return [f"bindings failed: {error}"]
    problems: list[str] = []
    for key, want in expect.items():
        got = bound.get(key)
        if canonical(got) != canonical(want):
            problems.append(f"bound {key!r}: expected {want!r}, got {got!r}")
    return problems


_SLICE_KEYS = {"offset", "length", "line", "column", "value"}


def reduce_slices(tree):
    """Reduce slice wire objects ({offset, length, line, column, value}) to
    their text — the comparison form the capture-test semantics expect.
    Other dicts pass through untouched."""
    if isinstance(tree, dict):
        if set(tree) == _SLICE_KEYS:
            return tree["value"]
        return {key: reduce_slices(value) for key, value in tree.items()}
    if isinstance(tree, list):
        return [reduce_slices(item) for item in tree]
    return tree


def _check_capture(tree, expect: dict) -> list[str]:
    """Corpus capture semantics: collect named captures from anywhere in
    the flattened tree (first value wins) and compare presence + value."""
    problems: list[str] = []
    captures: dict = {}

    def walk(value) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                captures.setdefault(key, item)
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(tree)
    for key, want in expect.items():
        if key not in captures:
            problems.append(f"capture {key!r} missing from tree")
        elif captures[key] != want:
            problems.append(f"capture {key!r}: expected {want!r}, got {captures[key]!r}")
    return problems
