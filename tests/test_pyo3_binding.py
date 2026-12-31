"""The compiled PyO3 binding (parsanol-py#177) against the ctypes path.

`parsanol._native` serves `parse_shaped` / `artifact.parse` and
`mask_open` / `mask_step` / `mask_free` for the default engine; setting
`_ffi._native = None` restores the ctypes binding (the sdist /
unsupported-platform fallback) and an explicit `NativeContext` pins its
own library. These pins hold the compiled path byte-identical to the
ctypes path and exercise the fallback.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
from pathlib import Path

import pytest

from parsanol import NativeContext, PargArtifact, ParseFailed, ParsanolError, _ffi
from parsanol._ffi import mask_advance, mask_available, mask_free, mask_open, mask_step

FIXTURES = Path(__file__).resolve().parent / "fixtures"
JSON_FIXTURE = FIXTURES / "constrain_json.json"
ISBN_FIXTURE = FIXTURES / "constrain_isbn.json"
ENTRY = "main"

# The official constrained-decoding bench's trajectory and vocabulary
# shape: 256 single-char head tokens plus distinct json-inert fillers.
DOC = ('{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, '
       '"deep": [true, null]}, "beta": "text"}')


def require_native() -> None:
    if _ffi._native is None:
        pytest.skip("the compiled binding is not built in this install")
    try:
        version = _ffi.engine_version()
    except Exception:  # noqa: BLE001 - no engine in this environment
        pytest.skip("no native engine in this environment")
    if not _ffi._native_eligible(None, version):
        pytest.skip("the compiled binding does not match the loaded engine")


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def bench_vocab(size: int) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    fillers: list[str] = []
    while len(chars) + len(fillers) < size:
        fillers.append(f"zz{len(fillers):06d}")
    return [(n, text) for n, text in enumerate(chars + fillers)]


def walk_prefixes() -> list[str]:
    forward: list[str] = []
    text = ""
    for byte in DOC.encode("utf-8")[:24]:
        forward.append(text)
        text += chr(byte)
    return (forward + list(reversed(forward[:12])) + [forward[3], forward[3]]
            + ['{"key": 1, "value": [10, 20', "[1", "[1, 2]", "zz"])


def outcome(artifact: PargArtifact, text: str, entry: str | None):
    """The parse result as a comparable value: (ok, shape) or (failed, wire)."""
    try:
        return ("ok", artifact.parse(text, entry))
    except ParseFailed as error:
        return ("failed", error.wire)


# -- parse -----------------------------------------------------------------


def test_the_extension_links_the_loaded_engine_version() -> None:
    require_native()
    assert _ffi._native.engine_version() == _ffi.engine_version()


def test_the_routed_parse_calls_the_extension(monkeypatch) -> None:
    require_native()
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    assert artifact.parse("[]", ENTRY) is not None
    assert artifact._packed_native_view() is None
    calls: list[str] = []
    real = _ffi._native.parse_shaped

    def spy(grammar_json, input_text):
        calls.append(input_text)
        return real(grammar_json, input_text)

    monkeypatch.setattr(_ffi._native, "parse_shaped", spy)
    assert _ffi.parse_shaped(artifact._grammar_json(ENTRY), "[]") is not None
    assert artifact.parse("{}", ENTRY) is not None
    assert calls == ["[]", "{}"]


def test_a_default_native_context_uses_the_extension(monkeypatch) -> None:
    """`NativeContext()` (no explicit library path) resolves the default
    engine, so it is served by the compiled binding like the module path."""
    require_native()
    calls: list[str] = []
    real = _ffi._native.parse_shaped

    def spy(grammar_json, input_text):
        calls.append(input_text)
        return real(grammar_json, input_text)

    monkeypatch.setattr(_ffi._native, "parse_shaped", spy)
    context = NativeContext()
    try:
        artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"),
                                native_context=context)
        assert artifact.parse("[]", ENTRY) is not None
        assert context.parse_shaped(artifact._grammar_json(ENTRY), "[]") is not None
    finally:
        context.close()
    assert calls == ["[]", "[]"]


def test_an_explicit_library_context_keeps_the_ctypes_path(monkeypatch) -> None:
    require_native()
    library = os.environ.get("PARSANOL_CDYLIB")
    if not library:
        for name in _ffi._LIB_NAMES:
            candidate = os.path.join(os.path.dirname(_ffi.__file__), "lib", name)
            if os.path.exists(candidate):
                library = candidate
                break
    if not library or not os.path.exists(library):
        pytest.skip("no explicit library path on this host")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the compiled binding served an explicit NativeContext")

    monkeypatch.setattr(_ffi._native, "parse_shaped", forbidden)
    context = NativeContext(library)
    try:
        artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"),
                                native_context=context)
        assert artifact.parse("[]", ENTRY) is not None
    finally:
        context.close()


def test_parse_is_identical_on_the_compiled_and_ctypes_paths(monkeypatch) -> None:
    """Every embedded fixture case (accept and reject) answers the same
    shape or failure wire on both bindings."""
    require_native()
    checked = 0
    for fixture in sorted(FIXTURES.glob("*.json")):
        try:
            artifact = PargArtifact(fixture.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - not a loadable artifact fixture
            continue
        tests = artifact.envelope.get("tests") or []
        for case in tests:
            kind = case.get("kind")
            if kind not in ("accept", "reject"):
                continue
            entry = case.get("entry")
            input_text = case["input"]
            compiled = outcome(artifact, input_text, entry)
            with monkeypatch.context() as patch:
                patch.setattr(_ffi, "_native", None)
                fallback = outcome(artifact, input_text, entry)
            assert compiled == fallback, f"{fixture.name} {kind} {input_text!r}"
            if kind == "accept":
                assert compiled[0] == "ok", f"{fixture.name}: {input_text!r}"
            else:
                assert compiled[0] == "failed", f"{fixture.name}: {input_text!r}"
            checked += 1
    assert checked >= 10, f"expected fixture cases, checked {checked}"


def test_parse_value_forms_match_the_ctypes_path(monkeypatch) -> None:
    """Numbers, escapes, unicode and deep nesting deserialize to the same
    Python objects on both bindings."""
    require_native()
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    deep = "[" * 60 + "1" + "]" * 60
    inputs = [
        "{}", "[]", "0", "-0", "-0.5e10", "1.5", "1234567890123456789",
        "18446744073709551615", "true", "false", "null",
        '{"a": [1, true, null], "b": "x\\nA", "c": "\\u00e9\\ud83d\\ude00"}',
        '"plain"', '"\\u00e9"', "[[[[[1]]]]]", deep,
    ]
    compiled = [outcome(artifact, text, ENTRY) for text in inputs]
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        fallback = [outcome(artifact, text, ENTRY) for text in inputs]
    assert compiled == fallback
    assert all(kind == "ok" for kind, _ in compiled), compiled


def constant_grammar() -> str:
    """A grammar whose shaped tree carries every non-string JSON value
    type (bool, int, nil, array, object) via Constant atoms."""
    return (
        '{"root":0,"atoms":[{"Constant":{"value":{"Hash":['
        '["b",{"Bool":true}],["f",{"Bool":false}],["n",{"Int":-7}],'
        '["s",{"Str":"x"}],["a",{"Array":[{"Int":1},{"Bool":false}]}]'
        ']}}}]}'
    )


def test_constant_shapes_deserialize_like_the_ctypes_path(monkeypatch) -> None:
    require_native()
    grammar = constant_grammar()
    compiled = _ffi.parse_shaped(grammar, "")
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        fallback = _ffi.parse_shaped(grammar, "")
    assert compiled == fallback
    assert compiled is not None
    # the engine's shaped tree wraps constants; walk it to the leaves and
    # check the Python value types exist
    leftovers = list(compiled.values()) if isinstance(compiled, dict) else [compiled]
    values = []
    stack = list(leftovers)
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
        else:
            values.append(item)
    assert True in values and False in values, values
    assert -7 in values, values
    assert "x" in values, values


def test_parse_shaped_grammar_and_envelope_inputs_match_the_ctypes_path(monkeypatch) -> None:
    require_native()
    grammar = '{"root": 0, "atoms": [{"Str": {"pattern": "ab"}}]}'
    envelope = JSON_FIXTURE.read_text(encoding="utf-8")
    cases = [
        (grammar, "ab"), (grammar, "zz"), (grammar, ""),
        (constant_grammar(), ""),
        (envelope, "[]"), (envelope, "{"),
        ("{not json", "x"),
    ]
    compiled = [_ffi.parse_shaped(text, item) for text, item in cases]
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        fallback = [_ffi.parse_shaped(text, item) for text, item in cases]
    assert compiled == fallback
    assert compiled[0] is not None
    assert compiled[1] is None
    assert compiled[3] is not None
    assert compiled[4] is not None
    assert compiled[5] is None
    assert compiled[6] is None
    # the failure wire after a refusal is the ctypes path's wire
    compiled_wire = _ffi.failure_wire(envelope, "{")
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        assert _ffi.failure_wire(envelope, "{") == compiled_wire


def test_packed_artifact_parse_matches_the_json_artifact(monkeypatch) -> None:
    require_native()
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    packed = PargArtifact.from_bytes(PargArtifact.pack(JSON_FIXTURE.read_text(encoding="utf-8")))
    try:
        for text in ("[]", "{}", '{"a": [1, true, null]}'):
            assert packed.parse(text, ENTRY) == artifact.parse(text, ENTRY), text
        with pytest.raises(ParseFailed):
            packed.parse("{", ENTRY)
    finally:
        packed.close()


def test_packed_parse_is_identical_on_the_compiled_and_ctypes_paths(monkeypatch) -> None:
    """A packed artifact's parse runs the extension's own loaded copy
    (`PargArtifact::parse_shape`); its shape and failure wire equal the
    ctypes path and the JSON artifact's parse."""
    require_native()
    text = JSON_FIXTURE.read_text(encoding="utf-8")
    data = PargArtifact.pack(text)
    inputs = ["[]", "{}", '{"a": [1, true, null]}', "0",
              "[" * 40 + "1" + "]" * 40, "{", "[1, 2", "nope"]
    artifact = PargArtifact.from_bytes(data)
    try:
        assert type(artifact._packed_native_view()) is _ffi._native.PackedArtifact
        compiled = [outcome(artifact, item, ENTRY) for item in inputs]
        assert compiled[0][0] == "ok"
        assert compiled[-1][0] == "failed"
        # accepted shapes equal the JSON artifact's (the failure wires'
        # rule_path differs by design: only the packed entry carries the
        # rule-name table)
        json_artifact = PargArtifact(text)
        accepted = [i for i, (kind, _) in enumerate(compiled) if kind == "ok"]
        assert [compiled[i] for i in accepted] == [
            outcome(json_artifact, inputs[i], ENTRY) for i in accepted]
    finally:
        artifact.close()
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        fallback_artifact = PargArtifact.from_bytes(data)
        try:
            assert fallback_artifact._packed_native_view() is None
            fallback = [outcome(fallback_artifact, item, ENTRY) for item in inputs]
        finally:
            fallback_artifact.close()
    assert compiled == fallback


def test_a_closed_packed_artifact_still_refuses_to_parse() -> None:
    require_native()
    artifact = PargArtifact.from_bytes(PargArtifact.pack(
        JSON_FIXTURE.read_text(encoding="utf-8")))
    assert artifact.parse("[]", ENTRY) is not None
    artifact.close()
    with pytest.raises(ParsanolError, match="closed"):
        artifact.parse("[]", ENTRY)
    with pytest.raises(ParsanolError, match="closed"):
        artifact.parse("[]", ENTRY)


def test_packed_parse_in_an_explicit_context_stays_on_ctypes(monkeypatch) -> None:
    require_native()
    library = os.environ.get("PARSANOL_CDYLIB")
    if not library:
        for name in _ffi._LIB_NAMES:
            candidate = os.path.join(os.path.dirname(_ffi.__file__), "lib", name)
            if os.path.exists(candidate):
                library = candidate
                break
    if not library or not os.path.exists(library):
        pytest.skip("no explicit library path on this host")
    data = PargArtifact.pack(JSON_FIXTURE.read_text(encoding="utf-8"))
    context = NativeContext(library)
    try:
        artifact = PargArtifact.from_bytes(data, native_context=context)
        try:
            assert artifact._packed_native_view() is None
            assert artifact.parse("[]", ENTRY) is not None
        finally:
            artifact.close()
    finally:
        context.close()


def test_the_ctypes_fallback_runs_when_the_extension_is_absent(monkeypatch) -> None:
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    expected = outcome(artifact, "[]", ENTRY)
    assert expected[0] == "ok"
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        assert _ffi._native_eligible(None, _ffi.engine_version()) is False
        fresh = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
        assert outcome(fresh, "[]", ENTRY) == expected
        assert outcome(fresh, "{", ENTRY)[0] == "failed"


def test_repeated_parses_do_not_leak_python_containers() -> None:
    require_native()
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    document = '{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7}}'
    artifact.parse(document, ENTRY)  # warm the grammar cache
    gc.collect()
    before = sum(1 for item in gc.get_objects() if isinstance(item, dict))
    for _ in range(100):
        tree = artifact.parse(document, ENTRY)
        assert tree is not None
        del tree
    gc.collect()
    after = sum(1 for item in gc.get_objects() if isinstance(item, dict))
    assert after <= before + 10, (before, after)


# -- mask ------------------------------------------------------------------


@pytest.mark.parametrize("vocab_size", [2048, 32768])
def test_the_mask_wire_is_byte_identical_on_the_compiled_and_ctypes_paths(
    vocab_size: int, monkeypatch
) -> None:
    require_native()
    require_mask()
    native = _ffi._native
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = bench_vocab(vocab_size)
    prefixes = walk_prefixes()
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        handle = mask_open(artifact, ENTRY, vocab)
        try:
            assert type(handle) is int
            fallback = [mask_step(handle, prefix) for prefix in prefixes]
            fallback_bytes = [mask_step(handle, prefix.encode("utf-8")) for prefix in prefixes]
        finally:
            mask_free(handle)
    assert fallback == fallback_bytes
    handle = mask_open(artifact, ENTRY, vocab)
    try:
        assert type(handle) is native.MaskSession
        for prefix, expected in zip(prefixes, fallback):
            assert mask_step(handle, prefix) == expected, prefix
            assert mask_step(handle, prefix.encode("utf-8")) == expected, prefix
            assert handle.step(prefix) == expected
        # the wire covers the whole vocabulary in u32 words and is live
        wire = mask_step(handle, "")
        assert len(wire) * 8 >= vocab_size
        assert (wire[ord("{") // 8] >> (ord("{") % 8)) & 1, "{ opens the document"
        assert (wire[256 // 8] >> (256 % 8)) & 1 == 0, "a filler never starts it"
    finally:
        mask_free(handle)


def test_a_sparse_vocabulary_wire_length_is_exact(monkeypatch) -> None:
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = [(1, "{"), (2, "}"), (10, "]")]
    handle = mask_open(artifact, ENTRY, vocab)
    try:
        wire = mask_step(handle, "")
        assert len(wire) == 4, "ids 1..10 fit one u32 word"
    finally:
        mask_free(handle)


def test_a_derived_terminal_vocabulary_opens_and_steps(monkeypatch) -> None:
    """vocab=None derives the engine's terminal vocabulary inside the
    extension; the wire length is sized on the first step."""
    require_native()
    require_mask()
    artifact = ISBN_FIXTURE.read_text(encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        handle = mask_open(artifact, "identifier")
        try:
            fallback = mask_step(handle, "")
        finally:
            mask_free(handle)
    handle = mask_open(artifact, "identifier")
    try:
        assert type(handle) is _ffi._native.MaskSession
        wire = mask_step(handle, "")
        assert wire == fallback
        assert wire and any(byte != 0 for byte in wire)
    finally:
        mask_free(handle)


def test_mask_errors_match_the_ctypes_path(monkeypatch) -> None:
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = bench_vocab(256)
    # open errors: unknown entry, bad artifact
    for args in (
        (artifact, "no-such-entry", vocab),
        ("not an artifact", None, vocab),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(_ffi, "_native", None)
            with pytest.raises(ParsanolError) as fallback:
                mask_open(*args)
        with pytest.raises(ParsanolError) as compiled:
            mask_open(*args)
        assert str(compiled.value) == str(fallback.value)
    # python-side vocabulary validation is unchanged
    with pytest.raises(ValueError, match="non-empty"):
        mask_open(artifact, ENTRY, [])
    with pytest.raises(TypeError, match="ints"):
        mask_open(artifact, ENTRY, [(True, "x")])
    with pytest.raises(ValueError, match="duplicate"):
        mask_open(artifact, ENTRY, [(1, "a"), (1, "b")])
    # step errors: invalid UTF-8 bytes, lone surrogate str, closed handle
    handle = mask_open(artifact, ENTRY, vocab)
    try:
        for bad in (b"\xff", "\ud800"):
            with monkeypatch.context() as patch:
                patch.setattr(_ffi, "_native", None)
                reference = mask_open(artifact, ENTRY, vocab)
                try:
                    with pytest.raises(Exception) as fallback_error:
                        mask_step(reference, bad)
                finally:
                    mask_free(reference)
            with pytest.raises(type(fallback_error.value)):
                mask_step(handle, bad)
    finally:
        mask_free(handle)
    with pytest.raises(ParsanolError):
        handle.step("{")
    mask_free(handle)  # idempotent
    handle.close()


def test_one_mask_session_is_stepped_from_three_threads() -> None:
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    handle = mask_open(artifact, ENTRY, bench_vocab(2048))
    texts = ("", "{", '{"key', '{"key": 1')
    expected = [mask_step(handle, text) for text in texts]
    seen: dict[int, list[bytes]] = {}
    errors: list[BaseException] = []
    barrier = threading.Barrier(3)

    def worker() -> None:
        try:
            barrier.wait()
            wires = [mask_step(handle, text) for text in texts]
            seen[threading.get_ident()] = wires
        except BaseException as error:  # pragma: no cover - failure reporting
            errors.append(error)

    try:
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, errors[0]
        assert len(seen) == 3
        for wires in seen.values():
            assert wires == expected
    finally:
        mask_free(handle)


def test_the_mask_falls_back_to_ctypes_without_the_extension(monkeypatch) -> None:
    require_mask()
    artifact = ISBN_FIXTURE.read_text(encoding="utf-8")
    vocab = [(1, "ISBN"), (2, " "), (3, ":"), (4, "0"), (5, "9"), (6, "7"),
             (7, "8"), (8, "-"), (9, "X"), (10, "978"), (11, "-0")]
    expected = None
    if _ffi._native is not None and _ffi._native_eligible(None, _ffi.engine_version()):
        handle = mask_open(artifact, "identifier", vocab)
        try:
            expected = mask_step(handle, "978")
        finally:
            mask_free(handle)
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        handle = mask_open(artifact, "identifier", vocab)
        try:
            assert type(handle) is int
            wire = mask_step(handle, "978")
        finally:
            mask_free(handle)
    if expected is not None:
        assert wire == expected
    assert wire and any(byte != 0 for byte in wire)


def test_the_advance_step_matches_whole_prefix_steps_on_the_compiled_path() -> None:
    """rs#1168: advancing token by token is the mask at the accumulated
    prefix — identical to mask_step on the whole prefix at every step, on
    both the function and the session method, with str and bytes tokens."""
    require_native()
    require_mask()
    native = _ffi._native
    if not hasattr(native, "mask_advance"):
        pytest.skip("the compiled binding predates the rs#1168 advance entry")
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = bench_vocab(2048)
    adv = mask_open(artifact, ENTRY, vocab)
    method = mask_open(artifact, ENTRY, vocab)
    ref = mask_open(artifact, ENTRY, vocab)
    try:
        assert type(adv) is native.MaskSession
        assert hasattr(adv, "advance")
        prefix = ""
        for step, ch in enumerate(DOC[:48]):
            prefix += ch
            expected = mask_step(ref, prefix)
            assert mask_advance(adv, ch) == expected, (step, prefix)
            assert method.advance(ch) == expected, (step, prefix)
        # bytes tokens, a multi-character token and the empty token
        prefix += "true"
        assert mask_advance(adv, b"true") == mask_step(ref, prefix)
        assert method.advance(b"true") == mask_step(ref, prefix)
        assert mask_advance(adv, "") == mask_step(ref, prefix)
        # rewind through mask_step, then advance from the rewound prefix
        rewind = '{"key": '
        assert mask_step(adv, rewind) == mask_step(ref, rewind)
        assert mask_advance(adv, "1") == mask_step(ref, rewind + "1")
        # a closed handle raises the same ParsanolError as mask_step
        mask_free(adv)
        with pytest.raises(ParsanolError):
            mask_advance(adv, "1")
    finally:
        mask_free(adv)
        mask_free(method)
        mask_free(ref)


def test_an_advance_on_a_derived_vocabulary_sizes_the_wire_without_moving_the_prefix() -> None:
    """vocab=None sizes the wire on the first call: the zero-capacity
    sizing call of the advance path must not consume the token."""
    require_native()
    require_mask()
    native = _ffi._native
    if not hasattr(native, "mask_advance"):
        pytest.skip("the compiled binding predates the rs#1168 advance entry")
    artifact = ISBN_FIXTURE.read_text(encoding="utf-8")
    adv = mask_open(artifact, "identifier")
    ref = mask_open(artifact, "identifier")
    try:
        assert mask_advance(adv, "ISBN") == mask_step(ref, "ISBN")
        assert mask_advance(adv, " ") == mask_step(ref, "ISBN ")
    finally:
        mask_free(adv)
        mask_free(ref)


def test_the_advance_step_matches_on_the_ctypes_path(monkeypatch) -> None:
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = bench_vocab(2048)
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        handle = mask_open(artifact, ENTRY, vocab)
        try:
            assert type(handle) is int
            lib = _ffi.load()
            if hasattr(lib, "parsanol_mask_advance_into"):
                ref = mask_open(artifact, ENTRY, vocab)
                try:
                    prefix = ""
                    for ch in DOC[:24]:
                        prefix += ch
                        assert mask_advance(handle, ch) == mask_step(ref, prefix)
                    prefix += "true"
                    assert mask_advance(handle, "true") == mask_step(ref, prefix)
                finally:
                    mask_free(ref)
            else:
                # an older cdylib: the advance entry is named as missing
                with pytest.raises(ParsanolError, match="parsanol_mask_advance_into"):
                    mask_advance(handle, "{")
        finally:
            mask_free(handle)


def test_the_binary_wire_matches_the_json_wire(monkeypatch) -> None:
    """The compiled parse door serves the engine's binary shaped-tree wire
    (rs#1172); its tree, its refusals and the artifact/ctypes paths stay
    equal to the JSON wire's (the 1.8.36 path, kept as `parse_shaped_json`)."""
    require_native()
    artifact = PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))
    grammar = artifact._grammar_json(ENTRY)
    accepted = ["[]", "{}", DOC, "0", "[1, 2.5, -3, true, false, null]",
                "[" * 40 + "1" + "]" * 40, '{"k": "héllo 🙂"}']
    for text in accepted:
        binary = _ffi._native.parse_shaped(grammar, text)
        json_wire = _ffi._native.parse_shaped_json(grammar, text)
        assert binary == json_wire, text
        assert binary == artifact.parse(text, ENTRY), text
    for text in ("{", "[1,", "nope"):
        assert _ffi._native.parse_shaped(grammar, text) is None
        assert _ffi._native.parse_shaped_json(grammar, text) is None
    compiled_wire = _ffi.failure_wire(artifact._grammar_json(ENTRY), "{")
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        assert _ffi.failure_wire(grammar, "{") == compiled_wire


def test_the_direct_vocab_list_matches_the_wire_path_on_awkward_inputs(
    monkeypatch,
) -> None:
    """rs#1206: the compiled mask_open reads the (id, text) list directly;
    every list outside the fast shape falls back to the JSON-wire path, and
    the fast path's own answers (out-of-order ids, repeated texts, an empty
    text, sparse ids, the error shapes) match the ctypes path exactly."""
    require_native()
    require_mask()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    prefixes = walk_prefixes()

    def compiled_and_fallback(vocab):
        handle = mask_open(artifact, ENTRY, vocab)
        try:
            compiled = [mask_step(handle, prefix) for prefix in prefixes]
        finally:
            mask_free(handle)
        with monkeypatch.context() as patch:
            patch.setattr(_ffi, "_native", None)
            reference = mask_open(artifact, ENTRY, vocab)
            try:
                fallback = [mask_step(reference, prefix) for prefix in prefixes]
            finally:
                mask_free(reference)
        return compiled, fallback

    # Out-of-order ids, repeated texts, an empty text, sparse ids.
    awkward = [(5, "e"), (2, "b"), (9, "a"), (3, ""), (7, "{"), (11, '"'),
               (13, "zz000001"), (21, "zz000001")]
    compiled, fallback = compiled_and_fallback(awkward)
    assert compiled == fallback
    # A non-tuple pair and a non-str text take the wire path; their answers
    # and refusals stay the ctypes path's.
    compiled, fallback = compiled_and_fallback([[1, "{"], [2, "}"]])
    assert compiled == fallback
    for bad in ([(1, b"bytes")], [(1, "a", "b")], [("x", "a")], [(1, 2)]):
        with pytest.raises(Exception) as compiled_error:
            mask_open(artifact, ENTRY, bad)
        with monkeypatch.context() as patch:
            patch.setattr(_ffi, "_native", None)
            with pytest.raises(Exception) as fallback_error:
                mask_open(artifact, ENTRY, bad)
        assert type(compiled_error.value) is type(fallback_error.value)
        assert str(compiled_error.value) == str(fallback_error.value)
    # Negative and beyond-u64 ids are the engine's wire refusals.
    for bad in ([(1, "a"), (-2, "b")], [(1, "a"), (2**64, "b")]):
        with pytest.raises(ParsanolError) as compiled_error:
            mask_open(artifact, ENTRY, bad)
        with monkeypatch.context() as patch:
            patch.setattr(_ffi, "_native", None)
            with pytest.raises(ParsanolError) as fallback_error:
                mask_open(artifact, ENTRY, bad)
        assert str(compiled_error.value) == str(fallback_error.value)

def test_unchanged_mask_steps_reuse_the_cached_wire_bytes(monkeypatch) -> None:
    """rs#1207: a step whose mask repeats the previous step's returns the
    same immutable bytes object (no wire allocation or zero-fill); a
    changed step returns a fresh wire equal to the ctypes path's, and the
    session releases its reference to the superseded wire (nothing left
    to a deferred-decref pool by the fastcall path)."""
    require_native()
    require_mask()
    native = _ffi._native
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    vocab = bench_vocab(2048)
    prefixes = walk_prefixes()
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        reference_handle = mask_open(artifact, ENTRY, vocab)
        try:
            reference = [mask_step(reference_handle, prefix) for prefix in prefixes]
        finally:
            mask_free(reference_handle)
    handle = mask_open(artifact, ENTRY, vocab)
    try:
        assert type(handle) is native.MaskSession
        previous_expected = None
        previous_wire = None
        for prefix, expected in zip(prefixes, reference):
            wire = mask_step(handle, prefix)
            assert wire == expected, prefix
            if previous_expected is not None:
                if expected == previous_expected:
                    assert wire is previous_wire, (
                        "an unchanged mask must return the same bytes object",
                        prefix,
                    )
                else:
                    assert wire is not previous_wire, (
                        "a changed mask must return a fresh bytes object",
                        prefix,
                    )
            # Repeating the same prefix repeats the mask: same object.
            again = mask_step(handle, prefix)
            assert again == expected and again is wire, prefix
            previous_expected = expected
            previous_wire = wire
    finally:
        mask_free(handle)

    # The advance path carries the same contract across the trajectory.
    handle = mask_open(artifact, ENTRY, vocab)
    try:
        prefix = ""
        expected_by_prefix = dict(zip(prefixes, reference))
        wire = mask_step(handle, "")
        for ch in DOC[:20]:
            prefix += ch
            wire = mask_advance(handle, ch)
            if prefix in expected_by_prefix:
                assert wire == expected_by_prefix[prefix], prefix
    finally:
        mask_free(handle)

    # A superseded wire is released by the session: after a later changed
    # step the only references to it are this test's own.
    probe_prefixes = ["", "{", "[", '"', '{"key": 1', '{"key": 2']
    expected_by_prefix = {}
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        reference_handle = mask_open(artifact, ENTRY, vocab)
        try:
            for prefix in probe_prefixes:
                expected_by_prefix[prefix] = mask_step(reference_handle, prefix)
        finally:
            mask_free(reference_handle)
    handle = mask_open(artifact, ENTRY, vocab)
    try:
        first_prefix = probe_prefixes[0]
        second_prefix = next(
            prefix
            for prefix in probe_prefixes[1:]
            if expected_by_prefix[prefix] != expected_by_prefix[first_prefix]
        )
        old = mask_step(handle, first_prefix)
        new = mask_step(handle, second_prefix)
        assert old == expected_by_prefix[first_prefix]
        assert new == expected_by_prefix[second_prefix]
        assert old is not new
        del new
        # `old` is held by this local only: the session left no reference
        # behind. Compared against a fresh local-only bytes of the same
        # content — sys.getrefcount's own convention changed in 3.14 and
        # free-threaded builds report biased counts, so an absolute
        # number is not portable.
        fresh = bytes(bytearray(old))
        assert fresh is not old and fresh == old
        assert sys.getrefcount(old) == sys.getrefcount(fresh)
    finally:
        mask_free(handle)

