"""parsanol — Python runtime for PARG artifacts.

Loads checksummed parsanol-tree/v2 artifacts and parses through the parsanol
C ABI (the same engine the Ruby, Rust, wasm, and TypeScript runtimes use).
"""

from .artifact import ParseFailed, PargArtifact, SchemaVersionError, apply_bindings
from .bindings import Bindings, BindingsError, canonical as canonical_value, collect_captures
from .canonical import canonical_json, checksum_hex, ruby_json_float, verify_checksum
from ._ffi import (
    NativeContext,
    ParsanolError,
    NativeResourceError,
    canonical_available,
    engine_version,
    export_available,
    load,
    generate_available,
    mask_available,
)

# Exports whose modules are not on the load leg: resolved on first read
# (PEP 562), so `import parsanol; PargArtifact.from_path(...)` never
# executes `bindings_artifact`, `canonical_gate`, or the `writer` module.
_LAZY_EXPORTS = {
    "BINDING_TARGETS": (".bindings_artifact", "BINDING_TARGETS"),
    "BINDINGS_ARTIFACT_KIND": (".bindings_artifact", "BINDINGS_ARTIFACT_KIND"),
    "BindingsArtifact": (".bindings_artifact", "BindingsArtifact"),
    "BindingsArtifactError": (".bindings_artifact", "BindingsArtifactError"),
    "SUPPORTED_BINDING_VERSION": (".bindings_artifact", "SUPPORTED_BINDING_VERSION"),
    "bindings_envelope": (".bindings_artifact", "bindings_envelope"),
    "canonical_json_rfc8785": (".canonical_gate", "canonical_json"),
    "canonical_sha256": (".canonical_gate", "canonical_sha256"),
    "render_templates": (".writer", "render_templates"),
    "VmSession": (".session", "VmSession"),
}


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


def __getattr__(name: str):
    # `__version__` resolves lazily (PEP 562). The installed
    # distribution's version stays authoritative (pyproject is the single
    # source; a hardcoded literal went stale in 0.1.2, ruby#369's packaging
    # twin) — but resolving it at import cost every cold start the whole
    # importlib.metadata machinery plus a distribution scan across
    # site-packages (~28 ms of the 42 ms load leg, 2026-12-03). Only a
    # caller that reads it pays.
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("parsanol")
        except PackageNotFoundError:  # running from a source checkout
            return "0.0.0.dev0"
    if name == "langs":
        # The language-pack door (`parsanol.langs`) is an explicit opt-in:
        # importing it reads the pack index, so it never loads with the
        # package. `import parsanol.langs` works without this branch;
        # this resolves the attribute on the package.
        import importlib

        module = importlib.import_module(f"{__name__}.langs")
        globals()[name] = module
        return module
    if name == "TestRun":
        # Resolves lazily (PEP 562), the same reason as `__version__`: the
        # class is a dataclass, and importing `dataclasses` (+inspect) at
        # package import cost +2.3 MB RSS on every load leg for a class
        # only `PargArtifact.run_tests` builds. Only a caller that names
        # it pays.
        from .test_run import TestRun

        return TestRun
    lazy = _LAZY_EXPORTS.get(name)
    if lazy is not None:
        module_name, attribute = lazy
        value = getattr(
            __import__(f"{__name__}{module_name}", fromlist=[attribute]), attribute
        )
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Bindings",
    "BindingsError",
    "PargArtifact",
    "ParseFailed",
    "SchemaVersionError",
    "ParsanolError", "NativeResourceError",
    "NativeContext",
    "TestRun",
    "VmSession",
    "apply_bindings",
    "canonical_available",
    "canonical_json",
    "canonical_json_rfc8785",
    "canonical_sha256",
    "canonical_value",
    "checksum_hex",
    "collect_captures",
    "engine_version",
    "load",
    "render_templates",
    "ruby_json_float",
    "verify_checksum",
    "__version__",
]
