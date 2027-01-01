"""ctypes binding for the parsanol C ABI (libparsanol cdylib).

The C surface is the same pure-portable ABI the Ruby ffi tier drives:
`parsanol_parg_parse` returns the shaped tree as JSON on success (null on
failure), `parsanol_parg_error` returns the failure wire as JSON, and
`parsanol_parg_free` releases both. Nothing here interprets trees — that is
`parsanol.artifact`'s job.
"""

from __future__ import annotations

import ctypes
import os

from ._json_lite import dumps, loads

# The compiled binding (parsanol-py#177): a PyO3 extension linked against
# the pinned engine. Absent on a pure-Python install (sdist / unsupported
# platform), where the ctypes path below runs unchanged.
#
# Imported lazily (rs#1216): the extension is a ~14 MB shared object whose
# dlopen costs ~1 ms of CPU on a cold start (more under memory pressure),
# and the artifact-load lane (`import parsanol; PargArtifact.from_path`)
# never needs it — the packed load runs through the ctypes library. The
# module `__getattr__` at the bottom resolves `_ffi._native` on first
# access (None when the extension is absent) and caches it; tests flipping
# `_ffi._native = None` force the ctypes path exactly as before.
def _load_native():
    try:
        from . import _native as module
    except (ImportError, OSError):  # pragma: no cover - the ctypes fallback
        return None
    return module


def _get_native():
    """The compiled binding module, or None; imported on first use."""
    if "_native" in globals():
        return globals()["_native"]
    module = _load_native()
    globals()["_native"] = module
    return module

# A mask handle: the compiled binding's session object (MaskSession), or
# the cdylib's opaque pointer integer on the ctypes path.
MaskHandle = object

# Locks come from the builtin `_thread` module (already in the interpreter
# at startup); importing `threading` costs ~0.5 ms of CPU on a cold load
# leg. A non-CPython implementation without `_thread` falls back to it.
try:
    import _thread

    _new_lock = _thread.allocate_lock
    _thread_id = _thread.get_ident
except ImportError:  # pragma: no cover - non-CPython
    import threading

    _new_lock = threading.Lock
    _thread_id = threading.get_ident

# Assigning argtypes/restype on a ctypes function costs ~1 us per call;
# the typed functions are cached once per loaded library (id-keyed with
# the library kept alive beside it, so a collected library never hands
# its id to a fresh one).
_TYPED_FNS: dict[int, tuple[ctypes.CDLL, dict]] = {}


def _typed_fn(lib: ctypes.CDLL, name: str, argtypes, restype):
    """The library's `name` function typed once; None when it is absent."""
    entry = _TYPED_FNS.get(id(lib))
    if entry is None or entry[0] is not lib:
        entry = (lib, {})
        _TYPED_FNS[id(lib)] = entry
    fn = entry[1].get(name)
    if fn is None:
        try:
            fn = getattr(lib, name)
        except AttributeError:
            return None
        fn.argtypes = argtypes
        fn.restype = restype
        entry[1][name] = fn
    return fn

_LIB_NAMES = (
    "libparsanol.dylib",
    "libparsanol.so",
    "parsanol.dll",  # cargo emits no lib prefix on windows
    "libparsanol.dll",
)


class ParsanolError(RuntimeError):
    """The engine reported a hard error (registration, loading, ABI)."""

class NativeResourceError(ParsanolError):
    """A structured native rule-recursion guard, never a syntax refusal."""
    def __init__(self, wire: dict):
        self.wire = wire
        self.category = wire["category"]
        self.depth = wire["depth"]
        self.max_depth = wire["max_depth"]
        super().__init__(f"native parser {self.category}: depth {self.depth}, limit {self.max_depth}")



def _candidate_paths(library_path: str | Path | None = None) -> list[str]:
    # Deferred: pathlib (with importlib.util) cost ~3 ms of every cold
    # import, paid only when the library actually loads. A plain
    # os.path join keeps even that load leg free of pathlib.
    if library_path is not None:
        return [str(library_path)]
    candidates: list[str] = []
    env = os.environ.get("PARSANOL_CDYLIB")
    if env:
        candidates.append(env)
    packaged = os.path.join(os.path.dirname(os.path.realpath(__file__)), "lib")
    for name in _LIB_NAMES:
        candidates.append(os.path.join(packaged, name))
    for name in _LIB_NAMES:
        candidates.append(name)  # system loader search
    return candidates


_lib: ctypes.CDLL | None = None
_version: str | None = None


def _load_library(library_path: str | Path | None = None) -> tuple[ctypes.CDLL, str]:

    """Load and bind one library without changing the default context."""

    errors: list[str] = []
    lib: ctypes.CDLL | None = None
    for candidate in _candidate_paths(library_path):
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError as error:  # noqa: PERF203 - small fixed list
            errors.append(f"{candidate}: {error}")
    if lib is None:
        raise ParsanolError(
            "libparsanol not found (build it with `cargo build -p parsanol-ffi "
            "--release` and point PARSANOL_CDYLIB at the dylib, or install a "
            "wheel that vendors it). Tried:\n  " + "\n  ".join(errors)
        )

    lib.parsanol_parg_parse.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.parsanol_parg_parse.restype = ctypes.c_void_p
    lib.parsanol_parg_error.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.parsanol_parg_error.restype = ctypes.c_void_p
    lib.parsanol_parg_free.argtypes = [ctypes.c_void_p]
    lib.parsanol_parg_free.restype = None
    # parsanol >= 0.18.19: the recovery export. Optional so an older cdylib
    # still loads; parse_recovering reports availability instead.
    if hasattr(lib, "parsanol_parg_parse_recovering"):
        lib.parsanol_parg_parse_recovering.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.parsanol_parg_parse_recovering.restype = ctypes.c_void_p
    # parsanol >= 1.5.45: the prepared-grammar ABI (decode and analyze a
    # grammar once, parse many inputs through the handle). Optional so an
    # older cdylib still loads; those keep the per-call grammar-wire path.
    if hasattr(lib, "parsanol_parg_grammar_prepare"):
        lib.parsanol_parg_grammar_prepare.argtypes = [ctypes.c_char_p]
        lib.parsanol_parg_grammar_prepare.restype = ctypes.c_void_p
        lib.parsanol_parg_parse_prepared.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.parsanol_parg_parse_prepared.restype = ctypes.c_void_p
        lib.parsanol_parg_error_prepared.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.parsanol_parg_error_prepared.restype = ctypes.c_void_p
        lib.parsanol_parg_grammar_free.argtypes = [ctypes.c_void_p]
        lib.parsanol_parg_grammar_free.restype = None
    # parsanol >= 1.7.0: the packed artifact (format v2) -- load a
    # verified artifact from bytes, prepare its entries into the handles
    # above, read its envelope, and pack a verified JSON artifact.
    # Optional so an older cdylib still loads; `packed_available()`
    # reports it instead.
    if hasattr(lib, "parsanol_parg_artifact_load"):
        lib.parsanol_parg_artifact_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.parsanol_parg_artifact_load.restype = ctypes.c_void_p
        lib.parsanol_parg_artifact_free.argtypes = [ctypes.c_void_p]
        lib.parsanol_parg_artifact_free.restype = None
        lib.parsanol_parg_artifact_prepare.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.parsanol_parg_artifact_prepare.restype = ctypes.c_void_p
        lib.parsanol_parg_artifact_small_envelope_json.argtypes = [ctypes.c_void_p]
        lib.parsanol_parg_artifact_small_envelope_json.restype = ctypes.c_void_p
        lib.parsanol_parg_artifact_envelope_json.argtypes = [ctypes.c_void_p]
        lib.parsanol_parg_artifact_envelope_json.restype = ctypes.c_void_p
        lib.parsanol_parg_pack.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
        lib.parsanol_parg_pack.restype = ctypes.c_void_p
        lib.parsanol_parg_pack_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.parsanol_parg_pack_free.restype = None
    # STATIC string — must never be freed (restype c_char_p copies it).
    lib.parsanol_version.argtypes = []
    lib.parsanol_version.restype = ctypes.c_char_p
    lib.parsanol_c_last_error.argtypes = []
    # STATIC string — must never be freed.
    lib.parsanol_c_last_error.restype = ctypes.c_char_p

    version = (lib.parsanol_version() or b"").decode("utf-8", errors="replace")
    return lib, version


class NativeContext:
    """An independent, lazily loaded C ABI library and its owned results.

    An explicit path is exclusive: failure never falls back to environment,
    packaged or system libraries. Sharing this object shares one native engine
    across artifacts without changing the module's default engine.
    """
    def __init__(self, library_path: str | Path | None = None):
        self.library_path = library_path
        self._lib: ctypes.CDLL | None = None
        self._version: str | None = None
        self._grammar_handles: dict[str, int] = {}
        self._handle_lock = _new_lock()

    def load(self) -> ctypes.CDLL:
        if self._lib is None:
            self._lib, self._version = _load_library(self.library_path)
        return self._lib

    def engine_version(self) -> str:
        self.load()
        assert self._version is not None
        return self._version

    def grammar_handle(self, grammar_json: str) -> int | None:
        """The engine's decoded-and-analyzed form of one grammar wire.

        Prepared once per grammar and reused by every later parse, so the
        engine stops decoding the same grammar on each call. None when
        this library predates the ABI or refuses the text; callers then
        take the grammar-wire path.
        """
        lib = self.load()
        if not hasattr(lib, "parsanol_parg_grammar_prepare"):
            return None
        handle = self._grammar_handles.get(grammar_json)
        if handle is not None:
            return handle
        with self._handle_lock:
            handle = self._grammar_handles.get(grammar_json)
            if handle is None:
                pointer = lib.parsanol_parg_grammar_prepare(grammar_json.encode("utf-8"))
                if not pointer:
                    return None
                handle = int(pointer)
                self._grammar_handles[grammar_json] = handle
        return handle

    def close(self) -> None:
        """Release the prepared grammars. Safe to call more than once."""
        with self._handle_lock:
            handles, self._grammar_handles = self._grammar_handles, {}
        if handles and self._lib is not None:
            for handle in handles.values():
                self._lib.parsanol_parg_grammar_free(ctypes.c_void_p(handle))

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown may have torn the library down
            pass

    def parse_shaped(self, grammar_json: str, input_text: str):
        return parse_shaped(grammar_json, input_text, context=self)

    def parse_with_compatibility(self, envelope_json, entry, input_text, compatibility):
        return parse_with_compatibility(envelope_json, entry, input_text, compatibility, context=self)

    def failure_wire(self, grammar_json: str, input_text: str) -> dict:
        return failure_wire(grammar_json, input_text, context=self)

    def recovery_available(self) -> bool:
        return recovery_available(context=self)

    def parse_recovering(self, envelope_json: str, entry: str | None, input_text: str) -> dict:
        return parse_recovering(envelope_json, entry, input_text, context=self)

    def export_grammar(self, artifact_json: str, target: str, recovery: bool = False) -> str:
        return export_grammar(artifact_json, target, recovery, context=self)

    def generate_grammar(self, artifact_json: str, variant: str, model_json: str) -> str:
        return generate_grammar(artifact_json, variant, model_json, context=self)

    # -- the packed artifact (format v2, parsanol >= 1.7.0) ---------------

    def packed_available(self) -> bool:
        return packed_available(context=self)

    def load_packed(self, data: bytes) -> int:
        return load_packed(data, context=self)

    def packed_artifact_free(self, handle: int) -> None:
        packed_artifact_free(handle, context=self)

    def packed_entry_handle(self, artifact: int, entry: str) -> int:
        return packed_entry_handle(artifact, entry, context=self)

    def packed_entry_free(self, handle: int) -> None:
        packed_entry_free(handle, context=self)

    def packed_envelope_json(self, artifact: int, *, whole: bool = False) -> str:
        return packed_envelope_json(artifact, whole=whole, context=self)

    def pack_artifact(self, envelope_text: str) -> bytes:
        return pack_artifact(envelope_text, context=self)

    def parse_shaped_prepared(self, handle: int, input_text: str):
        return parse_shaped_prepared(handle, input_text, context=self)

    def failure_wire_prepared(self, handle: int, input_text: str) -> dict:
        return failure_wire_prepared(handle, input_text, context=self)

    def mask_available(self) -> bool:
        return mask_available(context=self)

    def mask_open(self, artifact_json: str, entry: str | None = None,
                  vocab: list[tuple[int, str]] | None = None) -> MaskHandle:
        return mask_open(artifact_json, entry, vocab, context=self)

    def mask_step(self, handle: MaskHandle, prefix: str) -> bytes:
        return _mask_step_python(handle, prefix, context=self)

    def mask_update(self, handle: MaskHandle, artifact_json: str,
                    entry: str | None = None) -> bytes:
        return mask_update(handle, artifact_json, entry, context=self)

    def mask_advance_forced(self, handle: MaskHandle, token: str | bytes | None = None,
                            max_forced: int = 256):
        return _mask_advance_forced_python(handle, token, max_forced, context=self)

    def mask_accepting(self, handle: MaskHandle) -> bool:
        return _mask_accepting_python(handle, context=self)

    def mask_free(self, handle: MaskHandle) -> None:
        mask_free(handle, context=self)

    def parse_and_bind(self, envelope_json: str, entry: str | None, input_text: str) -> dict:
        return parse_and_bind(envelope_json, entry, input_text, context=self)

    def artifact_parse_and_bind_available(self) -> bool:
        return artifact_parse_and_bind_available(context=self)

    def artifact_parse_and_bind(self, artifact_handle: int, entry: str | None, input_text: str) -> dict:
        return artifact_parse_and_bind(artifact_handle, entry, input_text, context=self)

    def artifact_parse_with_compatibility(self, artifact_handle: int, entry: str | None,
                                          input_text: str, compatibility: str) -> dict:
        return artifact_parse_with_compatibility(artifact_handle, entry, input_text, compatibility, context=self)

    def artifact_parse_recovering(self, artifact_handle: int, entry: str | None, input_text: str) -> dict:
        return artifact_parse_recovering(artifact_handle, entry, input_text, context=self)

    # -- the canonical gate and the reverse writer (>= 1.8.1) -----------

    def canonical_available(self) -> bool:
        return canonical_available(context=self)

    def canonical_json(self, value_json: str) -> str:
        return canonical_json(value_json, context=self)

    def canonical_sha256(self, value_json: str) -> str:
        return canonical_sha256(value_json, context=self)

    def render_templates(self, values_json: str, templates_json: str) -> str:
        return render_templates(values_json, templates_json, context=self)

    # -- the normative text export (parsanol-rs#902) ----------------------

    def export_text(self, envelope_json: str, format: str) -> str:
        return export_text(envelope_json, format, context=self)


def load() -> ctypes.CDLL:
    """Load the default engine once, preserving existing lookup behavior."""
    global _lib, _version
    if _lib is None:
        _lib, _version = _load_library()
    return _lib


def engine_version() -> str:
    """The parsanol crate version compiled into the loaded cdylib."""
    load()
    assert _version is not None
    return _version


def _last_error(*, context: NativeContext | None = None) -> str:
    lib = context.load() if context is not None else load()
    pointer = lib.parsanol_c_last_error()
    if not pointer:
        return ""
    return pointer.decode("utf-8", errors="replace")


def _take_owned(pointer: int | None, *, context: NativeContext | None = None):
    """Read and free an owned result through the same library that created it."""
    lib = context.load() if context is not None else load()
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "null result with no error text")
    try:
        return ctypes.string_at(pointer).decode("utf-8", errors="replace")
    finally:
        lib.parsanol_parg_free(ctypes.c_void_p(pointer))


_grammar_handles: dict[str, int] = {}
_grammar_lock = _new_lock()


def _prepared_grammar(grammar_json: str, lib: ctypes.CDLL, *,
                      context: NativeContext | None) -> int | None:
    """The handle for one grammar wire, prepared on first use.

    None on a library without the prepared-grammar ABI or when the engine
    refuses the text: the caller then takes the grammar-wire path.
    """
    if context is not None:
        return context.grammar_handle(grammar_json)
    handle = _grammar_handles.get(grammar_json)
    if handle is not None:
        return handle
    with _grammar_lock:
        handle = _grammar_handles.get(grammar_json)
        if handle is None:
            if not hasattr(lib, "parsanol_parg_grammar_prepare"):
                return None
            pointer = lib.parsanol_parg_grammar_prepare(grammar_json.encode("utf-8"))
            if not pointer:
                return None
            handle = int(pointer)
            _grammar_handles[grammar_json] = handle
    return handle


# One SHAPE PARSER per (library, handle) — the parse call's binding diet
# (parsanol-py#169). `parse_shaped_prepared` used to rebuild its call
# setup on every call: `context.load()`, the `c_void_p(handle)` cell, the
# two CDLL attribute lookups, and `_take_owned`'s second `load()` with a
# `c_void_p` of its own for the free. The parser builds all of it once,
# so a call is one ctypes call into `parsanol_parg_parse_prepared`, the
# wire's read and UTF-8 decode, and the free. Unlike the mask stepper
# there is no shared buffer here (every call owns its result), so the key
# is (library, handle) with no thread component; the closure pins its
# library (the cache is id-keyed, and a collected library must never hand
# its id to a fresh one).
_PARSE_PARSERS: dict[tuple[int, int], object] = {}


def _shape_parser(lib: ctypes.CDLL, handle: int):
    """The prepared-grammar shaped-tree parser for one (library, handle),
    built once and cached. None when the library lacks the prepared
    grammar ABI: the caller then takes the un-hoisted path, which reports
    the missing export exactly as it did before."""
    key = (id(lib), handle)
    parser = _PARSE_PARSERS.get(key)
    if parser is not None:
        return parser
    parse = _typed_fn(
        lib, "parsanol_parg_parse_prepared",
        [ctypes.c_void_p, ctypes.c_char_p], ctypes.c_void_p,
    )
    free = _typed_fn(lib, "parsanol_parg_free", [ctypes.c_void_p], None)
    if parse is None or free is None:
        return None
    handle_p = ctypes.c_void_p(handle)

    def shaped(input_text: str, _pin=lib):
        # `_pin` keeps the library alive for the id-keyed cache (zero cost
        # at call time: a default argument). `ctypes.string_at` stays a
        # per-call module lookup: a caller may patch it (a test injects a
        # read failure that way), and the free must still run — hence the
        # try/finally around the read, exactly as `_take_owned` has it.
        pointer = parse(handle_p, input_text.encode("utf-8"))
        if not pointer:
            return None
        try:
            text = ctypes.string_at(pointer).decode("utf-8", errors="replace")
        finally:
            free(ctypes.c_void_p(pointer))
        return loads(text)

    _PARSE_PARSERS[key] = shaped
    return shaped


def _loaded_lib(context: NativeContext | None) -> ctypes.CDLL:
    """The library a call runs through: an already-loaded one is read
    straight off the context (or the module default) with no re-load."""
    if context is None:
        return _lib or load()
    return context._lib or context.load()


_NATIVE_ENGINE_VERSION: str | None = None


def _native_engine_version() -> str:
    global _NATIVE_ENGINE_VERSION
    if _NATIVE_ENGINE_VERSION is None:
        native = _get_native()
        try:
            _NATIVE_ENGINE_VERSION = (
                native.engine_version() if native is not None else ""
            )
        except Exception:  # pragma: no cover - a broken extension stays off
            _NATIVE_ENGINE_VERSION = ""
    return _NATIVE_ENGINE_VERSION


def _native_eligible(context: "NativeContext | None", version: str | None) -> bool:
    """Whether the compiled binding serves this call.

    The extension links the engine at the pinned commit: it serves the
    default context (no explicit library path) while the library loaded
    there reports the same engine version. An explicit `NativeContext`
    with its own library, or a library of another version (an older
    `PARSANOL_CDYLIB`), keeps the ctypes path.
    """
    if _get_native() is None or not version:
        return False
    if context is not None:
        if not isinstance(context, NativeContext) or context.library_path is not None:
            return False
    return version == _native_engine_version()


def _native_ready(context: "NativeContext | None" = None) -> bool:
    """Whether the compiled binding serves `context` (None = the default
    engine): the library there is loaded and reports the linked engine's
    version."""
    _loaded_lib(context)
    version = _version if context is None else context._version
    return _native_eligible(context, version)


def parse_shaped(grammar_json: str, input_text: str, *, context: NativeContext | None = None) -> dict | list | str | None:
    """Shaped (parsanol-shape) tree as Python objects; None on rejection."""
    native = _get_native()
    if context is None and native is not None:
        if _version is None:
            load()
        if _version == _native_engine_version() and type(grammar_json) is str and type(input_text) is str:
            try:
                return native.parse_shaped(grammar_json, input_text)
            except native.NativeError as error:
                raise ParsanolError(str(error)) from None
    lib = _loaded_lib(context)
    version = _version if context is None else context._version
    if (isinstance(grammar_json, str) and isinstance(input_text, str)
            and _native_eligible(context, version)):
        try:
            return native.parse_shaped(grammar_json, input_text)
        except native.NativeError as error:
            raise ParsanolError(str(error)) from None
    handle = _prepared_grammar(grammar_json, lib, context=context)
    if handle is not None:
        return parse_shaped_prepared(handle, input_text, context=context)
    pointer = lib.parsanol_parg_parse(grammar_json.encode("utf-8"), input_text.encode("utf-8"))
    if not pointer:
        return None
    return loads(_take_owned(pointer, context=context))


def parse_with_compatibility(envelope_json: str, entry: str, input_text: str,
                             compatibility: str, *, context: NativeContext | None = None) -> dict:
    """Explicit strict/Parslet parsing; requires the additive native policy ABI.

    Unknown policies and unsupported engines fail rather than silently falling
    back to a different parsing or diagnostic contract.
    """
    if compatibility not in ("strict", "parslet"):
        raise ValueError("compatibility must be 'strict' or 'parslet'")
    for label, value in (("artifact", envelope_json), ("entry", entry), ("input", input_text)):
        if not isinstance(value, str):
            raise TypeError(f"{label} must be a str")
        if "\x00" in value:
            raise ValueError(f"{label} must not contain NUL")
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_parse_with_compatibility"):
        raise ParsanolError("native engine does not expose explicit parsing compatibility")
    parse = lib.parsanol_parg_parse_with_compatibility
    parse.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    parse.restype = ctypes.c_void_p
    pointer = parse(envelope_json.encode("utf-8"), entry.encode("utf-8"),
                    input_text.encode("utf-8"), int(compatibility == "parslet"))
    result = loads(_take_owned(pointer, context=context))
    if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
        raise ParsanolError("invalid native compatibility result envelope")
    return result


def failure_wire(grammar_json: str, input_text: str, *, context: NativeContext | None = None) -> dict:
    """The failure wire (offset, expected, ...) for a rejected input."""
    lib = context.load() if context is not None else load()
    handle = _prepared_grammar(grammar_json, lib, context=context)
    if handle is not None:
        return failure_wire_prepared(handle, input_text, context=context)
    pointer = lib.parsanol_parg_error(grammar_json.encode("utf-8"), input_text.encode("utf-8"))
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "failure wire unavailable")
    result = loads(_take_owned(pointer, context=context))
    return result if isinstance(result, dict) else {}


def parse_shaped_prepared(handle: int, input_text: str, *, context: NativeContext | None = None):
    """`parse_shaped` through a prepared-grammar handle the CALLER owns
    (`packed_entry_handle`, or `parsanol_parg_grammar_prepare`): the
    tree as Python objects, None on rejection."""
    lib = _loaded_lib(context)
    parser = _PARSE_PARSERS.get((id(lib), handle))
    if parser is None:
        parser = _shape_parser(lib, handle)
    if parser is not None:
        return parser(input_text)
    pointer = lib.parsanol_parg_parse_prepared(ctypes.c_void_p(handle), input_text.encode("utf-8"))
    if not pointer:
        return None
    return loads(_take_owned(pointer, context=context))


def failure_wire_prepared(handle: int, input_text: str, *, context: NativeContext | None = None) -> dict:
    """The failure wire (offset, expected, ...) through a prepared-grammar
    handle the caller owns."""
    lib = context.load() if context is not None else load()
    pointer = lib.parsanol_parg_error_prepared(ctypes.c_void_p(handle), input_text.encode("utf-8"))
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "failure wire unavailable")
    result = loads(_take_owned(pointer, context=context))
    return result if isinstance(result, dict) else {}


def parse_and_bind(envelope_json: str, entry: str | None, input_text: str, *,
                   context: NativeContext | None = None) -> dict:
    """Parse `input_text` against a checksum-verified artifact envelope and
    apply the entry's bindings in one engine call: the bound attribute map.
    Raises ParsanolError on a rejected input or an artifact/entry error,
    carrying the engine's own diagnosis."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_parse_and_bind"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_parse_and_bind"
        )
    parse = lib.parsanol_parg_parse_and_bind
    parse.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    parse.restype = ctypes.c_void_p
    pointer = parse(
        envelope_json.encode("utf-8"),
        (entry.encode("utf-8") if entry is not None else None),
        input_text.encode("utf-8"),
    )
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "parse and bind unavailable")
    result = loads(_take_owned(pointer, context=context))
    return result if isinstance(result, dict) else {}


def artifact_parse_and_bind_available(*, context: NativeContext | None = None) -> bool:
    """Whether the loaded cdylib exports the handle-based parse+bind ABI
    (parsanol_parg_artifact_parse_and_bind, engine >= 1.8.0)."""
    lib = context.load() if context is not None else load()
    return hasattr(lib, "parsanol_parg_artifact_parse_and_bind")


def artifact_parse_and_bind(artifact_handle: int, entry: str | None, input_text: str, *,
                            context: NativeContext | None = None) -> dict:
    """Parse `input_text` and apply the entry's bindings against a loaded
    native artifact handle — skips whole-envelope JSON materialization,
    JSON re-decode, and SHA-256 re-verification on every call."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_artifact_parse_and_bind"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_artifact_parse_and_bind"
        )
    parse = lib.parsanol_parg_artifact_parse_and_bind
    parse.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    parse.restype = ctypes.c_void_p
    pointer = parse(
        ctypes.c_void_p(artifact_handle),
        (entry.encode("utf-8") if entry is not None else None),
        input_text.encode("utf-8"),
    )
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "parse and bind unavailable")
    result = loads(_take_owned(pointer, context=context))
    return result if isinstance(result, dict) else {}


def artifact_parse_with_compatibility(artifact_handle: int, entry: str | None,
                                      input_text: str, compatibility: str, *,
                                      context: NativeContext | None = None) -> dict:
    """The strict/parslet compatibility envelope against a loaded native
    artifact handle (engine >= 1.8.6): skips per-call envelope decode."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_artifact_parse_with_compatibility"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_artifact_parse_with_compatibility "
            "(requires parsanol >= 1.8.6)"
        )
    parse = lib.parsanol_parg_artifact_parse_with_compatibility
    parse.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    parse.restype = ctypes.c_void_p
    pointer = parse(
        ctypes.c_void_p(artifact_handle),
        (entry.encode("utf-8") if entry is not None else None),
        input_text.encode("utf-8"),
        compatibility.encode("utf-8"),
    )
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "compatibility parse unavailable")
    result = loads(_take_owned(pointer, context=context))
    return result if isinstance(result, dict) else {}


def artifact_parse_recovering(artifact_handle: int, entry: str | None, input_text: str, *,
                              context: NativeContext | None = None) -> dict:
    """The best-effort recovery envelope against a loaded native artifact
    handle (engine >= 1.8.6): skips per-call envelope decode."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_artifact_parse_recovering"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_artifact_parse_recovering "
            "(requires parsanol >= 1.8.6)"
        )
    parse = lib.parsanol_parg_artifact_parse_recovering
    parse.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    parse.restype = ctypes.c_void_p
    pointer = parse(
        ctypes.c_void_p(artifact_handle),
        (entry.encode("utf-8") if entry is not None else None),
        input_text.encode("utf-8"),
    )
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "recovery envelope unavailable")
    result = loads(_take_owned(pointer, context=context))
    return result if isinstance(result, dict) else {}


# The packed artifact (format v2): the file opens with these bytes.
PACKED_MAGIC = b"PARGBIN1"


def packed_available(*, context: NativeContext | None = None) -> bool:
    """Whether the loaded cdylib carries the packed-artifact ABI (>= 1.7.0)."""
    return hasattr(context.load() if context is not None else load(), "parsanol_parg_artifact_load")


def _require_packed(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "parsanol_parg_artifact_load"):
        raise ParsanolError(
            "native engine does not carry the packed-artifact ABI (parsanol >= 1.7.0)"
        )


def load_packed(data: bytes, *, context: NativeContext | None = None) -> int:
    """Load a packed artifact: the engine verifies one sha256 over the
    bytes and the envelope checks, and decodes only the small envelope.
    Returns the owned artifact handle -- `packed_artifact_free` releases
    it. Raises ParsanolError on a refused file (the digest, the format,
    the envelope checks)."""
    lib = context.load() if context is not None else load()
    _require_packed(lib)
    buffer = bytes(data)
    pointer = lib.parsanol_parg_artifact_load(buffer, len(buffer))
    if not pointer:
        raise ParsanolError(
            _last_error(context=context) or "packed artifact refused with no error text"
        )
    return int(pointer)


def packed_artifact_free(handle: int, *, context: NativeContext | None = None) -> None:
    """Release an artifact handle from `load_packed`, exactly once."""
    lib = context.load() if context is not None else load()
    lib.parsanol_parg_artifact_free(ctypes.c_void_p(handle))


def packed_entry_handle(artifact: int, entry: str, *, context: NativeContext | None = None) -> int:
    """An entry of a loaded packed artifact as a prepared-grammar handle;
    the entry's grammar decodes here, once. `packed_entry_free` releases it."""
    lib = context.load() if context is not None else load()
    pointer = lib.parsanol_parg_artifact_prepare(ctypes.c_void_p(artifact), entry.encode("utf-8"))
    if not pointer:
        raise ParsanolError(
            _last_error(context=context) or f"packed entry {entry!r} refused with no error text"
        )
    return int(pointer)


def packed_entry_free(handle: int, *, context: NativeContext | None = None) -> None:
    """Release a handle from `packed_entry_handle`, exactly once."""
    lib = context.load() if context is not None else load()
    lib.parsanol_parg_grammar_free(ctypes.c_void_p(handle))


def packed_envelope_json(artifact: int, *, whole: bool = False,
                         context: NativeContext | None = None) -> str:
    """The loaded packed artifact's envelope as JSON text: without the
    entry grammar bodies (`whole=False`), or the whole tree -- on a
    packed artifact every body decodes for it."""
    lib = context.load() if context is not None else load()
    read = (lib.parsanol_parg_artifact_envelope_json if whole
            else lib.parsanol_parg_artifact_small_envelope_json)
    return _take_owned(read(ctypes.c_void_p(artifact)), context=context)


def pack_artifact(envelope_text: str, *, context: NativeContext | None = None) -> bytes:
    """Verify a JSON artifact with the engine's own JSON load, then pack
    it (format v2). Deterministic: the same artifact packs to the same
    bytes. Raises ParsanolError when the JSON artifact does not verify."""
    lib = context.load() if context is not None else load()
    _require_packed(lib)
    length = ctypes.c_size_t(0)
    pointer = lib.parsanol_parg_pack(envelope_text.encode("utf-8"), ctypes.byref(length))
    if not pointer:
        raise ParsanolError(
            _last_error(context=context) or "packing refused with no error text"
        )
    try:
        return ctypes.string_at(pointer, length.value)
    finally:
        lib.parsanol_parg_pack_free(ctypes.c_void_p(pointer), length.value)


def recovery_available(*, context: NativeContext | None = None) -> bool:
    """Whether the loaded cdylib exports the recovery ABI (>= 0.18.19)."""
    return hasattr(context.load() if context is not None else load(), "parsanol_parg_parse_recovering")


def parse_recovering(
    envelope_json: str, entry: str | None, input_text: str, *, context: NativeContext | None = None
) -> dict:
    """The recovery envelope for an artifact envelope (checksum verified
    engine-side). Requires a cdylib with the recovery export."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_parse_recovering"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_parse_recovering "
            "(requires parsanol >= 0.18.19)"
        )
    pointer = lib.parsanol_parg_parse_recovering(
        envelope_json.encode("utf-8"),
        (entry.encode("utf-8") if entry is not None else None),
        input_text.encode("utf-8"),
    )
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "recovery envelope unavailable")
    result = loads(_take_owned(pointer, context=context))
    return result if isinstance(result, dict) else {}


def export_available(*, context: NativeContext | None = None) -> bool:
    """Whether the loaded cdylib exports the constrained-decoder export
    ABI (requires parsanol >= 0.20.16, the Rust-authoritative export)."""
    lib = context.load() if context is not None else load()
    return hasattr(lib, "parsanol_parg_export")


def export_grammar(artifact_json: str, target: str, recovery: bool = False,
                   *, context: NativeContext | None = None) -> str:
    """Lower a checksum-verified artifact to a constrained-decoder
    grammar form: target "xgrammar" (EBNF `name ::= body`) or
    "llguidance" (Lark `name: body`, `start:` prologue); `recovery`
    lowers each declared resync pattern as an escape alternative at the
    repetition spine. Rust is the authoritative lowering — the Python
    runtime inherits it through this C-ABI surface instead of a
    per-language port. An unsupported construct or a recursive grammar
    raises ParsanolError naming the construct.
    """
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_export"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_export "
            "(requires parsanol >= 0.20.16)"
        )
    export = lib.parsanol_parg_export
    export.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    export.restype = ctypes.c_void_p
    pointer = export(
        artifact_json.encode("utf-8"),
        target.encode("utf-8"),
        1 if recovery else 0,
    )
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "export unavailable")
    return _take_owned(pointer, context=context)


def generate_available(*, context: NativeContext | None = None) -> bool:
    """Whether the loaded cdylib exports the generation ABI (requires
    parsanol >= 0.20.19, the graduated generation path)."""
    lib = context.load() if context is not None else load()
    return hasattr(lib, "parsanol_parg_generate")


def generate_grammar(artifact_json: str, variant: str, model_json: str,
                     *, context: NativeContext | None = None) -> str:
    """Emit a render variant against a bound attribute map (rs#459
    slice 2 — the graduated generation path). `model_json` is the bound
    map as JSON text (what parse produces). Rust is the authoritative
    lowering — the Python runtime inherits it through this C-ABI
    surface instead of a per-language renderer.
    """
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_generate"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_generate "
            "(requires parsanol >= 0.20.19)"
        )
    generate = lib.parsanol_parg_generate
    generate.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    generate.restype = ctypes.c_void_p
    pointer = generate(
        artifact_json.encode("utf-8"),
        variant.encode("utf-8"),
        model_json.encode("utf-8"),
    )
    if not pointer:
        raise ParsanolError(_last_error(context=context) or "generate unavailable")
    return _take_owned(pointer, context=context)


def mask_available(*, context: NativeContext | None = None) -> bool:
    """Whether the loaded cdylib exports the constrained-decoding mask
    ABI (rs#530: parsanol_mask_open/step/free)."""
    lib = context.load() if context is not None else load()
    return hasattr(lib, "parsanol_mask_open")


def _vocab_wire_text(vocab: list[tuple[int, str]] | None) -> str | None:
    """Validate a (token id, text) vocabulary and encode the engine wire."""
    if vocab is None:
        return None
    if not vocab:
        raise ValueError("vocab must be a non-empty list of (id, text) pairs")
    seen: set[int] = set()
    for token_id, _text in vocab:
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("vocab ids must be ints")
        if token_id in seen:
            raise ValueError(f"duplicate token id {token_id} in vocab")
        seen.add(token_id)
    return dumps(
        [{"id": token_id, "text": text} for token_id, text in vocab],
        ensure_ascii=False,
    )


def _vocab_wire_len(vocab: list[tuple[int, str]]) -> int:
    """The mask wire's byte length for a validated vocabulary: the engine
    sizes one u32 word per 32 token ids up to the largest id (the same
    `vocab_size.div_ceil(32)` the oracle builds). Passed to the compiled
    binding so a step writes straight into its `bytes` result."""
    largest = max(token_id for token_id, _ in vocab)
    return ((largest + 1 + 31) // 32) * 4


def mask_open(artifact_json: str, entry: str | None = None,
              vocab: list[tuple[int, str]] | None = None,
              *, context: NativeContext | None = None) -> MaskHandle:
    """Open a constrained-decoding mask handle over a checksum-verified
    artifact entry and a tokenizer vocabulary (rs#530). `entry` may be
    None for the artifact's default entry; `vocab` is a list of
    (token id, decoded text) pairs and may be None to derive the
    vocabulary from the artifact's terminals (ids 1..n). Returns an
    opaque handle (free with mask_free); raises ParsanolError naming the
    failure (bad checksum, unknown entry, bad vocabulary).

    With the compiled binding loaded the handle is a native session
    object (steps run in-process, no ctypes round trip) and the
    vocabulary list is read directly by the extension — the JSON wire is
    only built for the ctypes path (rs#1206); otherwise the handle is
    the cdylib's opaque pointer integer.
    """
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_mask_open"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_mask_open (rs#530 mask ABI)"
        )
    version = context._version if context is not None else _version
    if (
        _native_eligible(context, version)
        and type(artifact_json) is str
        and (entry is None or type(entry) is str)
        and (vocab is None or type(vocab) is list)
    ):
        # The compiled binding's direct vocabulary-list open (rs#1206):
        # the (id, text) list is handed over as-is, no JSON wire built in
        # Python and parsed back in the engine. An older extension (or a
        # list outside the fast shape — `_VocabFallback`) takes the wire
        # path below unchanged.
        native = _get_native()
        open_direct = getattr(native, "mask_open", None)
        fallback = getattr(native, "_VocabFallback", None)
        if open_direct is not None and fallback is not None:
            try:
                return open_direct(artifact_json, entry, vocab, None)
            except fallback:
                pass
            except native.NativeError as error:
                raise ParsanolError(str(error)) from None
    vocab_wire = _vocab_wire_text(vocab)
    if _native_eligible(context, version):
        native = _get_native()
        wire_len = _vocab_wire_len(vocab) if vocab is not None else None
        try:
            return native.mask_open(artifact_json, entry, vocab_wire, wire_len)
        except native.NativeError as error:
            raise ParsanolError(str(error)) from None
    if vocab_wire is not None:
        vocab_wire = vocab_wire.encode("utf-8")
    open_fn = lib.parsanol_mask_open
    open_fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    open_fn.restype = ctypes.c_void_p
    handle = open_fn(
        artifact_json.encode("utf-8"),
        (entry.encode("utf-8") if entry is not None else None),
        vocab_wire,
    )
    if not handle:
        raise ParsanolError(_last_error(context=context) or "mask handle unavailable")
    return handle


def _mask_step_ctypes(handle: MaskHandle, prefix: str | bytes, *, context: NativeContext | None = None) -> bytes:
    """The ctypes path of `mask_step`: the cdylib's caller-buffer stepper
    (or the allocating ABI of an older cdylib), one closure per (library,
    handle, thread). Also the fallback the compiled binding calls for a
    handle it does not own."""
    if context is None:
        lib = _lib or load()
    else:
        lib = context._lib or context.load()
    key = (id(lib), handle, _thread_id())
    step = _MASK_STEPPERS.get(key)
    if step is None:
        step = _mask_stepper(lib, handle, key, context)
    return step(prefix.encode("utf-8") if isinstance(prefix, str) else prefix)


def _mask_advance_ctypes(handle: MaskHandle, token: str | bytes, *, context: NativeContext | None = None) -> bytes:
    """The ctypes path of `mask_advance` (rs#1168): the cdylib's
    `parsanol_mask_advance_into` stepper; the fallback for a handle the
    compiled binding does not own."""
    if context is None:
        lib = _lib or load()
    else:
        lib = context._lib or context.load()
    key = (id(lib), handle, _thread_id())
    advance = _MASK_ADVANCERS.get(key)
    if advance is None:
        advance = _mask_advancer(lib, handle, key, context)
    return advance(token.encode("utf-8") if isinstance(token, str) else token)


def _mask_step_python(handle: MaskHandle, prefix: str | bytes, *, context: NativeContext | None = None) -> bytes:
    """The next-step token bitmask at `prefix` (the consumed text so
    far), in the llguidance wire format: bit i of word i/32 (packed
    little-endian u32 words) = token i allowed. The bytes legitimately
    contain interior NULs — this returns the exact wire length, never
    stopping at a NUL. The buffer is freed engine-side before returning.
    `prefix` may be the UTF-8 bytes already (no re-encode on the hot path).

    The Python fallback of `_ffi.mask_step` (the compiled binding's
    `mask_step_dispatch`, when exported, is the public entry — resolved in
    the module `__getattr__`).
    """
    native = _get_native()
    if native is not None and type(handle) is native.MaskSession:
        try:
            return native.mask_step(handle, prefix)
        except native.NativeError as error:
            raise ParsanolError(str(error)) from None
    return _mask_step_ctypes(handle, prefix, context=context)


def _mask_advance_python(handle: MaskHandle, token: str | bytes, *, context: NativeContext | None = None) -> bytes:
    """Append the chosen token's text to the session's own prefix and
    return the next-step token bitmask at the extended prefix (rs#1168):
    the same bytes `mask_step(handle, previous_prefix + token)` returns, in
    the same llguidance wire format. Only the token crosses per step — the
    prefix is the session's, so the step is flat in the prefix length (a
    token-by-token generation is not quadratic in the prefix).

    The session's prefix is the artifact of its whole history: call
    `mask_step(handle, prefix)` to rewind to a (possibly shorter) prefix;
    advancing from the rewound prefix extends that one. A failed call
    (invalid UTF-8, a closed handle, a missing export) leaves the prefix
    unchanged.

    The Python fallback of `_ffi.mask_advance` (the compiled binding's
    `mask_advance_dispatch`, when exported, is the public entry).
    """
    native = _get_native()
    if native is not None and type(handle) is native.MaskSession:
        advance = getattr(native, "mask_advance", None)
        if advance is not None:
            try:
                return advance(handle, token)
            except native.NativeError as error:
                raise ParsanolError(str(error)) from None
        raise ParsanolError(
            "the loaded parsanol._native lacks mask_advance "
            "(rs#1168 mask advance ABI)"
        )
    return _mask_advance_ctypes(handle, token, context=context)


def _mask_update_ctypes(handle: MaskHandle, artifact_json: str, entry: str | None = None,
                        *, context: NativeContext | None = None) -> bytes:
    """The ctypes path of `mask_update` (rs#1231): the cdylib's
    `parsanol_mask_update`, which re-targets the handle over its committed
    prefix and writes the next-step mask there. Reached only for a handle
    the compiled binding does not own (an integer ctypes handle)."""
    if context is None:
        lib = _lib or load()
    else:
        lib = context._lib or context.load()
    update = _typed_fn(
        lib, "parsanol_mask_update",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p,
         ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)],
        ctypes.c_int,
    )
    if update is None:
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_mask_update "
            "(rs#1231 grammar-update ABI)"
        )
    key = (id(lib), handle, _thread_id())
    buf = _MASK_BUFFERS.get(key)
    if buf is None:
        buf = ctypes.create_string_buffer(4096)
        _MASK_BUFFERS[key] = buf
    out_len = ctypes.c_size_t()
    artifact_bytes = artifact_json.encode("utf-8")
    entry_bytes = entry.encode("utf-8") if entry is not None else None
    while True:
        rc = update(
            ctypes.c_void_p(handle),
            artifact_bytes,
            entry_bytes,
            ctypes.cast(buf, ctypes.c_void_p),
            len(buf),
            ctypes.byref(out_len),
        )
        if rc == _BUFFER_TOO_SMALL:
            buf = ctypes.create_string_buffer(out_len.value)
            _MASK_BUFFERS[key] = buf
            continue
        if rc != 0:
            raise ParsanolError(_last_error(context=context) or "mask update failed")
        return bytes(buf.raw[: out_len.value])


def mask_update(handle: MaskHandle, artifact_json: str, entry: str | None = None,
                *, context: NativeContext | None = None) -> bytes:
    """Re-target a live mask session to a new artifact entry over its
    committed prefix (rs#1231) and return the next-step token bitmask at
    that prefix, in the llguidance wire format — the same bytes `mask_step`
    / `mask_advance` return, and byte-identical to a fresh
    `mask_open(new)` replayed to the committed prefix.

    The committed prefix is the session's own: the text last stepped
    (`mask_step`) or advanced through (`mask_advance`). `entry=None`
    selects the new artifact's default entry. The session's vocabulary is
    reused (no vocabulary argument). A committed prefix the new grammar
    rejects raises ParsanolError naming the failure byte position, and
    leaves the session on its old grammar.
    """
    native = _get_native()
    if native is not None and type(handle) is native.MaskSession:
        try:
            return handle.update(artifact_json, entry)
        except native.NativeError as error:
            raise ParsanolError(str(error)) from None
    return _mask_update_ctypes(handle, artifact_json, entry, context=context)


def _mask_advance_forced_ctypes(handle: MaskHandle, token: str | bytes | None = None,
                                max_forced: int = 256, *,
                                context: NativeContext | None = None):
    """The ctypes path of `mask_advance_forced` (rs#1229): the cdylib's
    `parsanol_mask_advance_forced_into` entry — the mask wire into one
    buffer per (library, handle, thread) and the forced run as a JSON
    result (`{"tokens": [...], "text": ..., "count": N, "truncated": ...}`).
    Returns `(mask, forced_ids, forced_text, truncated)`."""
    if context is None:
        lib = _lib or load()
    else:
        lib = context._lib or context.load()
    fn = _typed_fn(
        lib, "parsanol_mask_advance_forced_into",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t,
         ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
         ctypes.POINTER(ctypes.c_void_p)],
        ctypes.c_int,
    )
    if fn is None:
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_mask_advance_forced_into "
            "(rs#1229 forced-token ABI)"
        )
    free = _typed_fn(lib, "parsanol_parg_free", [ctypes.c_void_p], None)
    if token is None:
        data = b""
    elif isinstance(token, str):
        data = token.encode("utf-8")
    elif isinstance(token, (bytes, bytearray)):
        data = bytes(token)
    else:
        raise TypeError("token must be str, bytes or None")
    key = (id(lib), handle, _thread_id())
    buf = _MASK_BUFFERS.get(key)
    if buf is None:
        buf = ctypes.create_string_buffer(4096)
        _MASK_BUFFERS[key] = buf
    handle_p = ctypes.c_void_p(handle)
    out_len = ctypes.c_size_t()
    out_len_p = ctypes.cast(ctypes.byref(out_len), ctypes.POINTER(ctypes.c_size_t))
    out_result = ctypes.c_void_p()
    out_result_p = ctypes.cast(ctypes.byref(out_result), ctypes.POINTER(ctypes.c_void_p))
    while True:
        rc = fn(handle_p, data, len(data), max_forced,
                ctypes.cast(buf, ctypes.c_void_p), len(buf), out_len_p, out_result_p)
        if rc == 0:
            break
        if rc != _BUFFER_TOO_SMALL:
            raise ParsanolError(
                _last_error(context=context) or f"mask advance forced failed (rc={rc})"
            )
        needed = out_len.value
        if needed <= len(buf):
            raise ParsanolError(
                _last_error(context=context) or f"mask advance forced failed (rc={rc})"
            )
        buf = ctypes.create_string_buffer(needed)
        _MASK_BUFFERS[key] = buf
    try:
        mask = buf.raw[:out_len.value]
        info = loads(ctypes.string_at(out_result))
    finally:
        if out_result.value:
            free(out_result)
    return mask, info["tokens"], info["text"], bool(info["truncated"])


def _mask_advance_forced_python(handle: MaskHandle, token: str | bytes | None = None,
                                max_forced: int = 256, *,
                                context: NativeContext | None = None):
    """The forced-token advance step (rs#1229): append `token`'s text to the
    session's own prefix (`None` = the state at the current prefix), then
    append the tokens the grammar forces — the vocabulary tokens spelling
    the allowed set's longest common prefix (the forced byte/char prefix) —
    until the next branching state or `max_forced` forced tokens. Returns
    `(mask, forced_ids, forced_text, truncated)`: the mask wire at the final
    state (the same bytes `mask_advance(handle, ...)` returns at that
    prefix), the forced token ids in append order, the forced text they
    cover, and whether the run stopped at `max_forced`.

    The compiled `parsanol._native` session steps through the engine's Rust
    API directly; any other handle takes the cdylib's
    `parsanol_mask_advance_forced_into` path."""
    native = _get_native()
    if native is not None and type(handle) is native.MaskSession:
        advance = getattr(native, "mask_advance_forced", None)
        if advance is not None:
            try:
                return advance(handle, token, max_forced)
            except native.NativeError as error:
                raise ParsanolError(str(error)) from None
        raise ParsanolError(
            "the loaded parsanol._native lacks mask_advance_forced "
            "(rs#1229 forced-token ABI)"
        )
    return _mask_advance_forced_ctypes(handle, token, max_forced, context=context)


def _mask_accepting_ctypes(handle: MaskHandle, *, context: NativeContext | None = None) -> bool:
    """The ctypes path of `mask_accepting` (rs#1237): the cdylib's
    `parsanol_mask_accepting` query — 1 when the session's current prefix
    parses completely (the prefix of its latest step), 0 otherwise; a
    negative return is a named engine refusal. Reached only for a handle
    the compiled binding does not own (an integer ctypes handle)."""
    if context is None:
        lib = _lib or load()
    else:
        lib = context._lib or context.load()
    fn = _typed_fn(lib, "parsanol_mask_accepting", [ctypes.c_void_p], ctypes.c_int)
    if fn is None:
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_mask_accepting "
            "(rs#1237 mask accepting ABI)"
        )
    rc = fn(ctypes.c_void_p(handle))
    if rc < 0:
        raise ParsanolError(
            _last_error(context=context) or f"mask accepting failed (rc={rc})"
        )
    return bool(rc)


def _mask_accepting_python(handle: MaskHandle, *, context: NativeContext | None = None) -> bool:
    """Whether the session's current prefix parses completely (rs#1237):
    the grammar's accepting state at the prefix of the session's latest
    step (`mask_step`, `mask_advance`, `mask_advance_forced`, `mask_update`).
    The step's own prefix parse already produced the verdict, so the query
    runs no parse and costs nothing per step — the stop-token policy reads
    it instead of re-parsing the prefix.

    The compiled `parsanol._native` session answers through the engine's
    Rust API (`mask_accepting`); any other handle takes the cdylib's
    `parsanol_mask_accepting` path."""
    native = _get_native()
    if native is not None and type(handle) is native.MaskSession:
        accepting = getattr(native, "mask_accepting", None)
        if accepting is not None:
            try:
                return bool(accepting(handle))
            except native.NativeError as error:
                raise ParsanolError(str(error)) from None
        raise ParsanolError(
            "the loaded parsanol._native lacks mask_accepting "
            "(rs#1237 mask accepting ABI)"
        )
    return _mask_accepting_ctypes(handle, context=context)


def __getattr__(name: str):
    """Resolve the compiled-binding entries lazily (rs#1216).

    `_ffi._native` triggers the extension import on first access (None when
    the extension is absent); the public `mask_step` / `mask_advance` names
    resolve to the extension's vectorcall dispatchers when it exports them
    (rs#1168: one call per step, no Python wrapper frame) and to the Python
    fallbacks otherwise. Each resolution is cached in the module globals, so
    a later access is a plain attribute read; a test assigning
    `_ffi._native = None` shadows the lazy lookup as before.
    """
    if name == "_native":
        return _get_native()
    if name == "mask_step":
        native = _get_native()
        fn = getattr(native, "mask_step_dispatch", None) if native is not None else None
        if fn is None:
            fn = _mask_step_python
        globals()["mask_step"] = fn
        return fn
    if name == "mask_advance":
        native = _get_native()
        fn = getattr(native, "mask_advance_dispatch", None) if native is not None else None
        if fn is None:
            fn = _mask_advance_python
        globals()["mask_advance"] = fn
        return fn
    if name == "mask_advance_forced":
        fn = _mask_advance_forced_python
        globals()["mask_advance_forced"] = fn
        return fn
    if name == "mask_accepting":
        fn = _mask_accepting_python
        globals()["mask_accepting"] = fn
        return fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# PARSANOL_ERROR_BUFFER_TOO_SMALL: the wire needs a longer buffer; the
# needed length comes back through out_len.
_BUFFER_TOO_SMALL = -6
# One mask buffer per (library, handle, thread): the engine fills it and
# the bytes are copied out before the call returns, so threads never share
# a buffer. The 32k-vocabulary wire is 4 KiB; larger vocabularies grow
# their own buffer once.
_MASK_BUFFERS: dict[tuple[int, int, int], ctypes.Array] = {}
# One STEPPER per (library, handle, thread) — rs#1079's binding diet.
# A step used to rebuild its call setup every time: two argtype lists,
# a c_void_p / c_size_t / byref / cast of the buffer, the key tuple. The
# stepper builds all of it once and a step is one ctypes call plus the
# wire copy. The closure pins its library (the cache is id-keyed, and a
# collected library must never hand its id to a fresh one).
_MASK_STEPPERS: dict[tuple[int, int, int], object] = {}
# The per-(library, handle, thread) incremental advancers (rs#1168), the
# same shape as `_MASK_STEPPERS` around `parsanol_mask_advance_into`.
_MASK_ADVANCERS: dict[tuple[int, int, int], object] = {}


def _mask_stepper(lib: ctypes.CDLL, handle: int, key: tuple[int, int, int],
                  context: "NativeContext | None"):
    """Build the per-(library, handle, thread) step closure, and cache it.

    Takes the caller-buffer ABI (`parsanol_mask_step_into`, parsanol >=
    1.8.23) when the library exports it; an older cdylib keeps the
    allocating `parsanol_mask_step` path with the same per-call setup
    hoisted out of the closure.
    """
    step_into = _typed_fn(
        lib, "parsanol_mask_step_into",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
         ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)],
        ctypes.c_int,
    )
    if step_into is None:
        stepper = _mask_stepper_allocating(lib, handle, context)
    else:
        stepper = _mask_stepper_into(lib, handle, key, context, step_into)
    _MASK_STEPPERS[key] = stepper
    return stepper


def _mask_stepper_into(lib: ctypes.CDLL, handle: int, key: tuple[int, int, int],
                       context: "NativeContext | None", step_into):
    return _mask_into_stepper(handle, key, context, step_into)


def _mask_advancer(lib: ctypes.CDLL, handle: int, key: tuple[int, int, int],
                   context: "NativeContext | None"):
    """Build the per-(library, handle, thread) incremental advancer (rs#1168)
    around the cdylib's `parsanol_mask_advance_into` (engine >= 1.8.37).
    A short buffer is refused without moving the session's prefix, so the
    grow-and-retry below is safe for the advance as it is for the step."""
    advance_into = _typed_fn(
        lib, "parsanol_mask_advance_into",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
         ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)],
        ctypes.c_int,
    )
    if advance_into is None:
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_mask_advance_into "
            "(rs#1168 mask advance ABI)"
        )
    advancer = _mask_into_stepper(handle, key, context, advance_into)
    _MASK_ADVANCERS[key] = advancer
    return advancer


def _mask_into_stepper(handle: int, key: tuple[int, int, int],
                       context: "NativeContext | None", call):
    """The caller-buffer stepper shared by `mask_step` (`step_into`) and
    `mask_advance` (`advance_into`): one ctypes call per step plus the wire
    copy, over one buffer per (library, handle, thread)."""
    handle_p = ctypes.c_void_p(handle)
    out_len = ctypes.c_size_t()
    out_len_p = ctypes.cast(ctypes.byref(out_len), ctypes.POINTER(ctypes.c_size_t))
    buf = _MASK_BUFFERS.get(key)
    if buf is None:
        buf = ctypes.create_string_buffer(4096)
        _MASK_BUFFERS[key] = buf
    buf_p = ctypes.cast(buf, ctypes.c_void_p)
    cap = len(buf)

    def step(data: bytes, _call=call) -> bytes:
        # `_call` keeps the typed function (and its library) alive for the
        # id-keyed cache (zero cost at call time: a default argument).
        nonlocal buf, buf_p, cap
        if _MASK_BUFFERS.get(key) is not buf:
            # the cache entry was replaced under us (a caller swapping the
            # buffer): adopt it, recreating when the entry is gone.
            buf = _MASK_BUFFERS.get(key)
            if buf is None:
                buf = ctypes.create_string_buffer(4096)
                _MASK_BUFFERS[key] = buf
            buf_p = ctypes.cast(buf, ctypes.c_void_p)
            cap = len(buf)
        rc = _call(handle_p, data, len(data), buf_p, cap, out_len_p)
        if rc != 0:
            if rc != _BUFFER_TOO_SMALL:
                raise ParsanolError(
                    _last_error(context=context) or f"mask step failed (rc={rc})"
                )
            # the wire needs a longer buffer: grow once and retry in place
            cap = out_len.value
            buf = ctypes.create_string_buffer(cap)
            _MASK_BUFFERS[key] = buf
            buf_p = ctypes.cast(buf, ctypes.c_void_p)
            rc = _call(handle_p, data, len(data), buf_p, cap, out_len_p)
            if rc != 0:
                raise ParsanolError(
                    _last_error(context=context) or f"mask step failed (rc={rc})"
                )
        return buf[:out_len.value]

    return step


def _mask_stepper_allocating(lib: ctypes.CDLL, handle: int,
                             context: "NativeContext | None"):
    """The pre-1.8.23 cdylib: `parsanol_mask_step` allocates the wire and
    the binding frees it. Same hoisted setup, same returned bytes."""
    step = _typed_fn(
        lib, "parsanol_mask_step",
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
         ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)],
        ctypes.c_int,
    )
    if step is None:
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_mask_step (rs#530 mask ABI)"
        )
    free = _typed_fn(lib, "parsanol_parg_free", [ctypes.c_void_p], None)
    handle_p = ctypes.c_void_p(handle)
    out = ctypes.c_void_p()
    out_len = ctypes.c_size_t()
    out_p = ctypes.byref(out)
    out_len_p = ctypes.byref(out_len)

    def run(data: bytes, _pin=lib) -> bytes:
        rc = step(handle_p, data, len(data), out_p, out_len_p)
        if rc != 0:
            raise ParsanolError(
                _last_error(context=context) or f"mask step failed (rc={rc})"
            )
        try:
            return ctypes.string_at(out, out_len.value)
        finally:
            if free is not None:
                free(ctypes.c_void_p(out.value))

    return run


def mask_free(handle: MaskHandle, *, context: NativeContext | None = None) -> None:
    """Release a mask handle from mask_open. A freed handle must never
    be stepped again."""
    native = _get_native()
    if native is not None and type(handle) is native.MaskSession:
        handle.close()
        return
    lib = context.load() if context is not None else load()
    free = _typed_fn(lib, "parsanol_mask_free", [ctypes.c_void_p], None)
    if free is None:
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_mask_free (rs#530 mask ABI)"
        )
    free(ctypes.c_void_p(handle))
    # The allocator can hand a freed handle's address to the next
    # mask_open: drop every thread's cached stepper/advancer/buffer entry
    # for this (library, handle) so the new handle never inherits them.
    # A freed handle must never be stepped again.
    lib_id = id(lib)
    for cache in (_MASK_BUFFERS, _MASK_STEPPERS, _MASK_ADVANCERS):
        for key in [key for key in list(cache)
                    if key[0] == lib_id and key[1] == handle]:
            cache.pop(key, None)


# The canonical gate and the reverse writer (engine >= 1.8.1): RFC 8785 and
# the emission templates are the engine's, so no runtime ports either. A
# value map crosses as JSON text in both directions.


def canonical_available(*, context: NativeContext | None = None) -> bool:
    """Whether the loaded cdylib exports the canonical-gate and
    reverse-writer ABI (requires parsanol >= 1.8.1)."""
    lib = context.load() if context is not None else load()
    return hasattr(lib, "parsanol_parg_canonical_json")


def canonical_json(value_json: str, *, context: NativeContext | None = None) -> str:
    """The RFC 8785 (JCS) canonical JSON of one value tree, JSON text in
    and canonical text out. NOT the artifact checksum's canonicalization
    (`parsanol.canonical`): this one sorts keys by UTF-16 code unit and
    spells floats the ECMAScript way. Raises ParsanolError when the text is
    not one JSON value."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_canonical_json"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_canonical_json "
            "(requires parsanol >= 1.8.1)"
        )
    canonical = lib.parsanol_parg_canonical_json
    canonical.argtypes = [ctypes.c_char_p]
    canonical.restype = ctypes.c_void_p
    pointer = canonical(value_json.encode("utf-8"))
    if not pointer:
        raise ParsanolError(
            _last_error(context=context) or "canonical JSON unavailable"
        )
    return _take_owned(pointer, context=context)


def canonical_sha256(value_json: str, *, context: NativeContext | None = None) -> str:
    """The lowercase hex sha256 of `canonical_json`: the canonical gate a
    runtime checks its own value map against."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_canonical_sha256"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_canonical_sha256 "
            "(requires parsanol >= 1.8.1)"
        )
    digest = lib.parsanol_parg_canonical_sha256
    digest.argtypes = [ctypes.c_char_p]
    digest.restype = ctypes.c_void_p
    pointer = digest(value_json.encode("utf-8"))
    if not pointer:
        raise ParsanolError(
            _last_error(context=context) or "canonical digest unavailable"
        )
    return _take_owned(pointer, context=context)


def render_templates(values_json: str, templates_json: str, *,
                     context: NativeContext | None = None) -> str:
    """Render a value map through the emission templates keyed by its
    attributes (both as JSON text), in the map's own order. Raises
    ParsanolError when a value has no template or a template names a field
    the captures do not carry: the writer never drops a value silently."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_render_templates"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_render_templates "
            "(requires parsanol >= 1.8.1)"
        )
    render = lib.parsanol_parg_render_templates
    render.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    render.restype = ctypes.c_void_p
    pointer = render(values_json.encode("utf-8"), templates_json.encode("utf-8"))
    if not pointer:
        raise ParsanolError(
            _last_error(context=context) or "render unavailable"
        )
    return _take_owned(pointer, context=context)


# The normative text export (parsanol-rs#902): the ABNF/EBNF rendering is the
# engine's, so no runtime ports it. An artifact envelope crosses as JSON text
# and the grammar document comes back.


def export_text(envelope_json: str, format: str, *,
                context: NativeContext | None = None) -> str:
    """Render an artifact envelope (JSON text) as normative grammar text:
    `format` is "abnf" (RFC 5234 with RFC 7405 strings) or "ebnf" (the W3C
    XML notation) -- the document published beside the artifact, carrying
    its "##" doc comments and a header pinning the artifact checksum. A pure
    function of the envelope as given. Raises ParsanolError on an unknown
    format or a construct no dialect spells: the construct is named, never
    silently dropped."""
    lib = context.load() if context is not None else load()
    if not hasattr(lib, "parsanol_parg_export_text"):
        raise ParsanolError(
            "the loaded libparsanol lacks parsanol_parg_export_text "
            "(requires parsanol >= 1.8.5)"
        )
    export = lib.parsanol_parg_export_text
    export.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    export.restype = ctypes.c_void_p
    pointer = export(envelope_json.encode("utf-8"), format.encode("utf-8"))
    if not pointer:
        raise ParsanolError(
            _last_error(context=context) or "text export unavailable"
        )
    return _take_owned(pointer, context=context)
