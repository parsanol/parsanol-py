"""The load leg's import diet: `import parsanol` pulls neither `dataclasses`
(+2.3 MB RSS through `inspect`, 2026-12-03) nor the canonical mirror's
`hashlib` (+2.1 MB through OpenSSL); `TestRun` stays a dataclass, resolved
lazily like the package's `__version__`."""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

import parsanol
from parsanol import PargArtifact

FIXTURE = Path(__file__).parent / 'fixtures/editions/base.json'
HEAVY = ('dataclasses', 'inspect', 'hashlib')


def imported_after(code: str) -> list[str]:
    """Which of the heavy stdlib modules a fresh interpreter imported
    after running `code`."""
    probe = (
        "import json, sys, parsanol\n"
        f"{code}\n"
        "print(json.dumps(sorted(m for m in %r if m in sys.modules)))\n"
    ) % (HEAVY,)
    done = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_import_pulls_neither_dataclasses_nor_openssl():
    assert imported_after('pass') == []


def test_import_pulls_neither_typing_nor_threading_nor_lazy_modules():
    # parsanol#974: `typing` (+1.2 ms) and `threading` (+0.5 ms) left the
    # import leg, the modules no load path reads stay lazy, and the JSON
    # envelope is decoded through the `_json` C scanner (`_json_lite`), so
    # the `json` package (and `re`, ~4 ms on a cold 3.10 interpreter) is
    # not imported by the load lane either.
    #
    # On CPython 3.13/3.14 the stdlib chain `ctypes` -> `sysconfig` ->
    # `threading` pulls `threading` before parsanol's own imports run
    # (`_ffi` binds the ctypes fallback, and a free-threaded 3.14 build is
    # a load target — parsanol-py#183). Those stdlib imports are the
    # interpreter's, not the load leg's: subtract the baseline imported by
    # `import ctypes` alone, and require parsanol to add nothing.
    names = ('typing', 'threading', 'json',
             'parsanol.bindings_artifact', 'parsanol.canonical_gate',
             'parsanol.writer')

    def probe(code: str) -> list[str]:
        script = (
            "import sys\n"
            f"{code}\n"
            f"print('|'.join(m for m in {names!r} if m in sys.modules))\n"
        )
        done = subprocess.run([sys.executable, '-c', script],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return [name for name in done.stdout.strip().split('|') if name]

    baseline = set(probe('import ctypes'))
    imported = probe('import parsanol')
    assert [name for name in imported if name not in baseline] == [], imported
    assert 'parsanol.bindings_artifact' not in imported
    assert 'parsanol.canonical_gate' not in imported
    assert 'parsanol.writer' not in imported
    assert 'typing' not in imported and 'json' not in imported


def test_the_lazy_exports_resolve_on_first_read():
    from parsanol import (
        BINDING_TARGETS,
        BINDINGS_ARTIFACT_KIND,
        BindingsArtifact,
        BindingsArtifactError,
        SUPPORTED_BINDING_VERSION,
        bindings_envelope,
        canonical_json_rfc8785,
        canonical_sha256,
        render_templates,
    )

    assert BINDING_TARGETS and BINDINGS_ARTIFACT_KIND and SUPPORTED_BINDING_VERSION
    assert callable(bindings_envelope) and callable(canonical_sha256)
    assert callable(canonical_json_rfc8785) and callable(render_templates)
    assert issubclass(BindingsArtifactError, ValueError) and isinstance(BindingsArtifact, type)


def test_the_json_lite_reader_matches_stdlib_and_falls_back_on_malformed():
    from parsanol import _json_lite

    value = {"a": [1, 2.5, "é😀\n\t\"\\", None, True, False], "b": {"c": -3, "d": []}}
    for ascii_ in (True, False):
        text = json.dumps(value, ensure_ascii=ascii_)
        assert _json_lite.loads(text) == json.loads(text)
    with pytest.raises(json.JSONDecodeError):
        _json_lite.loads('{"a": }')


def test_the_json_scanner_context_satisfies_the_runtime():
    # Python 3.15's json decoder added `array_hook`: `_json.make_scanner`
    # reads it from the context at build time and passes it to parse_array
    # (parsanol-py#158).
    from parsanol import _json_lite

    assert _json_lite._SCAN_ONCE is not None
    assert hasattr(_json_lite._CONTEXT, 'array_hook')
    assert _json_lite.loads('[[], [1, [2]]]') == [[], [1, [2]]]
    assert _json_lite._parse_array(('[]', 1), None, tuple) == ((), 2)


def test_the_artifact_load_leg_never_loads_openssl():
    # The mirror's digest is CPython's builtin sha256 (`_sha2`/`_sha256`),
    # the backend hashlib itself falls back to without OpenSSL: the load
    # leg verifies without loading the OpenSSL backend (+1.6-2.1 MB).
    modules = imported_after(f'parsanol.PargArtifact(open({str(FIXTURE)!r}).read())')
    assert 'dataclasses' not in modules
    assert 'inspect' not in modules
    assert 'hashlib' not in modules


def test_the_builtin_digest_is_sha256():
    import hashlib

    from parsanol.canonical import _sha256_hex

    for data in (b'', b'abc', 'k\0é中\n'.encode('utf-8'), bytes(range(256)) * 40):
        assert _sha256_hex(data) == hashlib.sha256(data).hexdigest()


def test_testrun_resolves_lazily_and_stays_a_dataclass():
    run = parsanol.TestRun
    assert dataclasses.is_dataclass(run)
    assert [field.name for field in dataclasses.fields(run)] == ['total', 'failures', 'skipped']
    assert run(total=1, failures=[], skipped=['a']).ok
    assert not run(total=1, failures=['x'], skipped=[]).ok
    assert dataclasses.asdict(run(total=1, failures=[], skipped=[])) == {
        'total': 1, 'failures': [], 'skipped': []}
    assert parsanol.artifact.TestRun is run  # the module it used to live in


def test_run_tests_still_builds_a_testrun():
    run = PargArtifact.from_path(FIXTURE).run_tests()
    assert isinstance(run, parsanol.TestRun)
    assert dataclasses.asdict(run).keys() == {'total', 'failures', 'skipped'}


def test_the_mirror_verifies_once_an_artifact_loads():
    # The deferred `hashlib` inside `checksum_hex`: a tampered envelope
    # still fails the gate at load, with the mirror's message.
    envelope = json.loads(FIXTURE.read_text())
    envelope['tampered'] = 1  # a key the producer did not seal
    with pytest.raises(ValueError, match='checksum mismatch'):
        PargArtifact(json.dumps(envelope))
    assert PargArtifact.from_path(FIXTURE).entry_names()  # the sealed one loads


def test_the_load_leg_imports_neither_re_nor_the_native_extension():
    # rs#1216: the artifact-load lane (`import parsanol;
    # PargArtifact.from_path`, the same-host load axis) must not pay the
    # `re` import (the schema-version check is a plain string split) nor
    # the compiled binding (~14 MB `.so`, dlopened lazily on the first
    # native use; the JSON and packed loads run through the ctypes
    # library). The probe imports nothing before `parsanol` — `json`
    # would pull `re` in itself.
    def imported(code: str) -> list[str]:
        probe = (
            "import sys\n"
            f"{code}\n"
            "print('|'.join(m for m in ('re', 'parsanol._native') if m in sys.modules))\n"
        )
        done = subprocess.run([sys.executable, '-c', probe],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return [name for name in done.stdout.strip().split('|') if name]

    fixture = str(FIXTURE)
    edition2 = str(Path(__file__).parent / 'fixtures/constrain_json.json')
    assert imported('import parsanol') == []
    assert imported(
        'import parsanol\n'
        f'a = parsanol.PargArtifact.from_path({fixture!r})\n'
        f'text = open({edition2!r}, encoding="utf-8").read()\n'
        'packed = parsanol.PargArtifact.from_bytes(parsanol.PargArtifact.pack(text))\n'
        'assert a.entry_names() and packed.entry_names()\n'
    ) == []


def test_the_native_binding_and_mask_entries_resolve_lazily():
    # rs#1216: `_ffi._native`, `mask_step` and `mask_advance` are resolved
    # by the module __getattr__ on first read (cached in the module
    # globals afterwards), so a load-only process never imports the
    # extension while the mask call still gets the extension's vectorcall
    # dispatcher.
    from parsanol import _ffi

    native = _ffi._native
    if native is None:
        pytest.skip('the compiled binding is not available')
    assert _ffi._native is native
    assert _ffi.mask_step is (
        getattr(native, 'mask_step_dispatch', None) or _ffi._mask_step_python
    )
    assert _ffi.mask_advance is (
        getattr(native, 'mask_advance_dispatch', None) or _ffi._mask_advance_python
    )
    assert vars(_ffi)['mask_step'] is _ffi.mask_step

