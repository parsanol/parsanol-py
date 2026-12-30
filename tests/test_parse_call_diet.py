"""The parse call's binding diet (parsanol-py#169).

`parse_shaped_prepared` resolves ONE parser per (library, handle): the
typed `parsanol_parg_parse_prepared`, the `c_void_p(handle)` cell and the
typed free are built once, so a call is a single ctypes call plus the
wire's read, UTF-8 decode, free and JSON flatten. Everything the diet
hoisted out of the call is setup only — the RESULT may not move. These
pins hold it to the published path: the un-hoisted call body (a fresh
`c_void_p`, `load()`, `_take_owned`) and the one-shot grammar-wire entry
the prepared ABI was introduced to equal.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

from parsanol import NativeContext, PargArtifact, ParseFailed, _ffi

FIXTURES = Path(__file__).resolve().parent / "fixtures"
JSON_FIXTURE = FIXTURES / "constrain_json.json"
ENTRY = "main"


@pytest.fixture(scope="module", autouse=True)
def _ctypes_binding():
    """This module pins the ctypes binding's own diet (the shipped
    fallback): drive it with the compiled binding disabled. Module-scoped
    so it is active before the module-scoped fixtures below open their
    handles. The compiled path's parity with it is pinned in
    test_pyo3_binding.py."""
    saved = _ffi._native
    _ffi._native = None
    try:
        yield
    finally:
        _ffi._native = saved

ACCEPTED = (
    '{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, "deep": [true, null]}}',
    "[]",
    "{}",
    '{"a": "text with \\"escapes\\" and \\u00e9"}',
    "[1, 2, 3, 4, 5]",
)
# rejections: the parser answers None, exactly as the published path does
REJECTED = (
    "{",
    "[1, 2",
    '{"a": }',
    "nope",
)
INPUTS = ACCEPTED + REJECTED


def published(lib, handle: int, text: str):
    """The published 1.8.26.0 `parse_shaped_prepared` body, statement for
    statement: a fresh c_void_p, the module's `load()`, `_take_owned`."""
    pointer = lib.parsanol_parg_parse_prepared(ctypes.c_void_p(handle), text.encode("utf-8"))
    if not pointer:
        return None
    return _ffi.loads(_ffi._take_owned(pointer))


def one_shot(lib, grammar_json: str, text: str):
    """The grammar-wire entry the prepared ABI must equal."""
    pointer = lib.parsanol_parg_parse(grammar_json.encode("utf-8"), text.encode("utf-8"))
    if not pointer:
        return None
    return _ffi.loads(_ffi._take_owned(pointer))


def key_of(lib, handle: int) -> tuple[int, int]:
    return (id(lib), handle)


def drop_cache(lib, handle: int) -> None:
    _ffi._PARSE_PARSERS.pop(key_of(lib, handle), None)


@pytest.fixture(scope="module")
def prepared():
    """One artifact, grammar handle and warm parser for the module."""
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    grammar_json = artifact._grammar_json(ENTRY)
    artifact.parse("[]", ENTRY)  # prepares the grammar handle
    handle = _ffi._grammar_handles[grammar_json]
    return artifact, grammar_json, handle


def test_the_parser_result_is_the_published_path_result(prepared) -> None:
    """Accepted and rejected inputs: the diet's result (tree, None) is the
    published body's result, and the one-shot grammar-wire result."""
    _, grammar_json, handle = prepared
    lib = _ffi.load()
    for text in INPUTS:
        expected = published(lib, handle, text)
        assert _ffi.parse_shaped_prepared(handle, text) == expected, text
        assert expected == one_shot(lib, grammar_json, text), text
        assert _ffi.parse_shaped(grammar_json, text) == expected, text


def test_artifact_parse_matches_the_published_path(prepared) -> None:
    """`PargArtifact.parse` (JSON load) goes through the same parser and
    returns the published body's tree; a rejection raises the same
    ParseFailed wire."""
    artifact, grammar_json, handle = prepared
    lib = _ffi.load()
    for text in ACCEPTED:
        assert artifact.parse(text, ENTRY) == published(lib, handle, text), text
    for text in REJECTED:
        with pytest.raises(ParseFailed) as caught:
            artifact.parse(text, ENTRY)
        assert caught.value.wire == _ffi.failure_wire(grammar_json, text), text


def test_packed_artifact_parse_matches_the_json_load(prepared, tmp_path) -> None:
    """A packed artifact parses through its own entry handle and the same
    per-handle parser: identical trees on accepted and rejected inputs."""
    artifact, _, _ = prepared
    data = PargArtifact.pack(JSON_FIXTURE.read_text(encoding="utf-8"))
    packed = PargArtifact.from_bytes(data)
    for text in ACCEPTED:
        assert packed.parse(text, ENTRY) == artifact.parse(text, ENTRY), text
    for text in REJECTED:
        with pytest.raises(ParseFailed):
            packed.parse(text, ENTRY)
        with pytest.raises(ParseFailed):
            artifact.parse(text, ENTRY)


def test_one_parser_per_handle_and_no_rebuild_per_call(prepared) -> None:
    """The parser is built once per (library, handle) and reused: call
    after call hands back the same closure, with no cache miss."""
    _, _, handle = prepared
    lib = _ffi.load()
    drop_cache(lib, handle)
    assert key_of(lib, handle) not in _ffi._PARSE_PARSERS
    first = _ffi.parse_shaped_prepared(handle, "[]")
    parser = _ffi._PARSE_PARSERS[key_of(lib, handle)]
    assert _ffi.parse_shaped_prepared(handle, "[]") == first
    assert _ffi._PARSE_PARSERS[key_of(lib, handle)] is parser
    assert _ffi._shape_parser(lib, handle) is parser, "no rebuild per call"


def test_the_parser_through_a_native_context() -> None:
    """A NativeContext keys its parser on its own library and answers the
    same tree as the published path and the grammar-wire one-shot."""
    context = NativeContext()
    lib = context.load()
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"), native_context=context)
    grammar_json = artifact._grammar_json(ENTRY)
    handle = context.grammar_handle(grammar_json)
    assert handle is not None
    try:
        for text in ACCEPTED:
            expected = published(lib, handle, text)
            assert expected is not None
            assert _ffi.parse_shaped_prepared(handle, text, context=context) == expected, text
            assert context.parse_shaped_prepared(handle, text) == expected, text
            assert artifact.parse(text, ENTRY) == expected, text
            assert expected == one_shot(lib, grammar_json, text), text
        for text in REJECTED:
            assert published(lib, handle, text) is None, text
            assert _ffi.parse_shaped_prepared(handle, text, context=context) is None, text
            assert one_shot(lib, grammar_json, text) is None, text
            with pytest.raises(ParseFailed):
                artifact.parse(text, ENTRY)
        assert key_of(lib, handle) in _ffi._PARSE_PARSERS
    finally:
        context.close()
        drop_cache(lib, handle)


def test_a_read_failure_still_frees_the_native_result() -> None:
    """The parser's try/finally keeps the free on the reading thread's
    library even when the wire read raises — the published path's contract."""
    context = NativeContext()
    lib = context.load()
    freed: list[int] = []
    native_free = lib.parsanol_parg_free
    handle = context.grammar_handle('{"root":0,"atoms":[{"Str":{"pattern":"x"}}]}')

    def release(pointer):
        freed.append(pointer.value)
        native_free(pointer)

    try:
        lib.parsanol_parg_free = release  # the parser binds the free it sees
        drop_cache(lib, handle)
        assert context.parse_shaped_prepared(handle, "x") is not None
        assert freed and freed[-1]

        def fail_read(pointer):
            raise UnicodeError("injected read failure after a real native allocation")

        with pytest.MonkeyPatch.context() as local:
            local.setattr(_ffi.ctypes, "string_at", fail_read)
            with pytest.raises(UnicodeError):
                context.parse_shaped_prepared(handle, "x")
        assert len(freed) == 2, "the failed read still freed its native result"
        assert all(pointer for pointer in freed)
    finally:
        lib.parsanol_parg_free = native_free
        drop_cache(lib, handle)
        context.close()


def test_a_library_without_the_prepared_abi_keeps_the_unhoisted_path(monkeypatch) -> None:
    """When the typed lookup cannot resolve `parsanol_parg_parse_prepared`
    (an older cdylib), no parser is cached and the caller takes the
    un-hoisted body, which reports the missing export as it always did."""
    context = NativeContext()
    handle = context.grammar_handle('{"root":0,"atoms":[{"Str":{"pattern":"x"}}]}')
    lib = context.load()
    real_typed_fn = _ffi._typed_fn
    drop_cache(lib, handle)

    def without_prepared(lib_, name, argtypes, restype):
        if name == "parsanol_parg_parse_prepared":
            return None
        return real_typed_fn(lib_, name, argtypes, restype)

    try:
        monkeypatch.setattr(_ffi, "_typed_fn", without_prepared)
        assert _ffi._shape_parser(lib, handle) is None
        assert _ffi.parse_shaped_prepared(handle, "x", context=context) is not None
        assert key_of(lib, handle) not in _ffi._PARSE_PARSERS
        monkeypatch.undo()
        # the exported symbol still resolves on a real library: next call caches
        assert _ffi.parse_shaped_prepared(handle, "x", context=context) is not None
        assert key_of(lib, handle) in _ffi._PARSE_PARSERS
    finally:
        monkeypatch.undo()
        drop_cache(lib, handle)
        context.close()


def test_parsers_are_per_library_and_per_handle() -> None:
    """Two handles of one library, and one handle of two libraries, are
    separate parser entries — never one parser shared across libraries."""
    grammar = '{"root":0,"atoms":[{"Str":{"pattern":"x"}}]}'
    other = '{"root":0,"atoms":[{"Str":{"pattern":"y"}}]}'
    first = NativeContext()
    second = NativeContext()
    try:
        lib1, lib2 = first.load(), second.load()
        h1 = first.grammar_handle(grammar)
        h1b = first.grammar_handle(other)
        h2 = second.grammar_handle(grammar)
        assert h1 is not None and h1b is not None and h2 is not None
        assert _ffi.parse_shaped_prepared(h1, "x", context=first) is not None
        assert _ffi.parse_shaped_prepared(h1b, "y", context=first) is not None
        assert _ffi.parse_shaped_prepared(h2, "x", context=second) is not None
        parsers = _ffi._PARSE_PARSERS
        assert key_of(lib1, h1) in parsers and key_of(lib1, h1b) in parsers
        assert key_of(lib2, h2) in parsers
        assert parsers[key_of(lib1, h1)] is not parsers[key_of(lib1, h1b)], \
            "one parser per handle"
        if lib1 is not lib2:
            assert parsers[key_of(lib1, h1)] is not parsers[key_of(lib2, h2)], \
                "one parser per library"
    finally:
        first.close()
        second.close()
        for context in (first, second):
            lib = context._lib
            if lib is not None:
                for key in [key for key in list(_ffi._PARSE_PARSERS)
                            if key[0] == id(lib)]:
                    _ffi._PARSE_PARSERS.pop(key, None)
