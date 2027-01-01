"""The accepting-state query (parsanol-rs#1237).

`mask_accepting(handle)` reports whether the session's current prefix
parses completely — the grammar's accepting state at the prefix of the
session's latest step (`mask_step`, `mask_advance`, `mask_advance_forced`,
`mask_update`). The step's own prefix parse already produced the verdict,
so the query runs no parse: it replaces the per-step full-prefix
`PargArtifact.parse` the stop-token policy paid.

The pins below run on the ctypes cdylib path (`parsanol_mask_accepting`)
and, when the compiled binding is built, hold the compiled path
byte-identical to it. The invalid-regex pin checks that `mask_open`
rejects a grammar whose `Re` terminal does not compile with a named error
instead of opening a silently-dead session.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from parsanol import ParseFailed, PargArtifact, ParsanolError, _ffi, checksum_hex
from parsanol._ffi import (
    mask_accepting,
    mask_advance,
    mask_advance_forced,
    mask_available,
    mask_free,
    mask_open,
    mask_step,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
JSON_FIXTURE = FIXTURES / "constrain_json.json"
JSON_ENTRY = "main"
# Tokens enough to spell the JSON forms the tests step: `{}`, `"a"`, `1`,
# `[]`, `{"a":1}` and partial prefixes of them.
JSON_VOCAB = [
    (1, "{"),
    (2, "}"),
    (3, '"'),
    (4, "a"),
    (5, ":"),
    (6, ","),
    (7, "1"),
    (8, " "),
    (9, "["),
    (10, "]"),
]

FORCED_FIXTURE = FIXTURES / "constrain_forced.json"
FORCED_ENTRY = "main"
FORCED_VOCAB = [
    (1, "{"),
    (2, '"'),
    (3, "name"),
    (4, ":"),
    (5, " "),
    (6, "h"),
    (7, "i"),
    (8, "0"),
    (9, "}"),
]


def require_accepting() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")
    native = _ffi._native
    if native is not None:
        if getattr(native, "mask_accepting", None) is None:
            pytest.skip("the compiled binding lacks mask_accepting (rs#1237)")
        return
    try:
        lib = _ffi.load()
    except Exception:  # noqa: BLE001 - no engine in this environment
        pytest.skip("no engine library in this environment")
    if not hasattr(lib, "parsanol_mask_accepting"):
        pytest.skip("the loaded libparsanol lacks the rs#1237 mask accepting ABI")


def _drop_mask_cache(handle) -> None:
    """Drop the ctypes binding's per-(lib, handle, thread) stepper/buffer
    entries for a freed ctypes handle, so a later handle reusing the
    address never inherits them (test_mask_step_diet pins the cache)."""
    if type(handle) is not int:
        return
    lib = _ffi.load()
    for key in [key for key in list(_ffi._MASK_BUFFERS)
                if key[0] == id(lib) and key[1] == handle]:
        _ffi._MASK_BUFFERS.pop(key, None)
        _ffi._MASK_STEPPERS.pop(key, None)


def accepts(artifact_text: str, entry: str, prefix: str) -> bool:
    """The full-prefix parse the adapters used as the accepting probe."""
    artifact = PargArtifact(artifact_text)
    try:
        artifact.parse(prefix, entry)
        return True
    except ParseFailed:
        return False


def test_accepting_tracks_the_prefix_and_matches_a_full_parse() -> None:
    require_accepting()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")

    handle = mask_open(artifact, JSON_ENTRY, JSON_VOCAB)
    try:
        # A fresh session has not stepped a prefix yet.
        assert mask_accepting(handle) is False

        for prefix in [
            "",
            "{",
            "{}",
            '{"a"',
            '{"a":1}',
            '{"a":1,',
            "[]",
            '"a"',
            "1",
            "x",
        ]:
            mask_step(handle, prefix)
            want = accepts(artifact, JSON_ENTRY, prefix)
            assert mask_accepting(handle) is want, prefix

        # Repeated stepping at the same prefix is stable; a rewind flips
        # the bit back.
        mask_step(handle, "{}")
        assert mask_accepting(handle) is True
        mask_step(handle, "{}")
        assert mask_accepting(handle) is True
        mask_step(handle, "{")
        assert mask_accepting(handle) is False
    finally:
        mask_free(handle)
        _drop_mask_cache(handle)


def test_accepting_after_advance_and_forced_steps() -> None:
    require_accepting()
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    handle = mask_open(artifact, JSON_ENTRY, JSON_VOCAB)
    try:
        mask_step(handle, "")
        mask_advance(handle, "{")
        assert mask_accepting(handle) is False
        mask_advance(handle, "}")
        assert mask_accepting(handle) is True
    finally:
        mask_free(handle)
        _drop_mask_cache(handle)

    # The forced-token step leaves the verdict at the state it ended on:
    # the forced closing brace completes the document.
    forced_artifact = FORCED_FIXTURE.read_text(encoding="utf-8")
    forced = mask_open(forced_artifact, FORCED_ENTRY, FORCED_VOCAB)
    try:
        _, ids, text, _ = mask_advance_forced(forced, None, 64)
        assert ids == [1, 2, 3, 2, 4, 5]
        assert text == '{"name": '
        assert mask_accepting(forced) is False
        # "0" followed by the forced closing brace completes the document.
        _, ids, text, _ = mask_advance_forced(forced, "0", 64)
        assert (ids, text) == ([9], "}")
        assert mask_accepting(forced) is True
        assert mask_accepting(forced) is accepts(
            forced_artifact, FORCED_ENTRY, '{"name": 0}'
        )
        # A forced step with nothing left to force keeps the accepting state.
        _, ids, text, _ = mask_advance_forced(forced, None, 64)
        assert (ids, text) == ([], "")
        assert mask_accepting(forced) is True
    finally:
        mask_free(forced)
        _drop_mask_cache(forced)


def test_the_compiled_path_matches_the_ctypes_path(monkeypatch) -> None:
    require_accepting()
    if _ffi._native is None:
        pytest.skip("the compiled binding is not built in this install")
    artifact = JSON_FIXTURE.read_text(encoding="utf-8")
    script = ["", "{", "{}", '{"a"', '{"a":1}', "{}", "x"]
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        results = []
        handle = mask_open(artifact, JSON_ENTRY, JSON_VOCAB)
        try:
            assert type(handle) is int
            for prefix in script:
                mask_step(handle, prefix)
                results.append((mask_accepting(handle), mask_step(handle, prefix)))
        finally:
            mask_free(handle)
            _drop_mask_cache(handle)
    handle = mask_open(artifact, JSON_ENTRY, JSON_VOCAB)
    try:
        assert type(handle) is not int, "the compiled MaskSession is expected"
        for prefix, expected in zip(script, results):
            step_wire = mask_step(handle, prefix)
            assert (mask_accepting(handle), step_wire) == expected, prefix
    finally:
        mask_free(handle)
        _drop_mask_cache(handle)


def _invalid_regex_artifact() -> str:
    """The json fixture with one `Re` atom's pattern replaced by `(` and
    a valid checksum re-baked."""
    payload = json.loads(JSON_FIXTURE.read_text(encoding="utf-8"))
    payload.pop("byte_checksum", None)
    payload.pop("checksum", None)
    atoms = payload["entries"][JSON_ENTRY]["grammar"]["atoms"]
    for atom in atoms:
        if "Re" in atom:
            atom["Re"]["pattern"] = "("
            break
    else:  # pragma: no cover - the fixture has Re atoms
        raise AssertionError("the json fixture has a Re atom")
    payload["checksum"] = checksum_hex(payload)
    return json.dumps(payload)


def test_invalid_regex_is_rejected_at_mask_open(monkeypatch) -> None:
    require_accepting()
    invalid = _invalid_regex_artifact()
    with pytest.raises(ParsanolError) as caught:
        mask_open(invalid, JSON_ENTRY, JSON_VOCAB)
    message = str(caught.value)
    assert "invalid regex" in message and 'pattern "("' in message, message

    # The same named refusal on the ctypes path (the engine's
    # `parsanol_mask_open` last_error), never a silently-dead session.
    if _ffi._native is not None:
        with monkeypatch.context() as patch:
            patch.setattr(_ffi, "_native", None)
            with pytest.raises(ParsanolError) as caught:
                mask_open(invalid, JSON_ENTRY, JSON_VOCAB)
            message = str(caught.value)
            assert "invalid regex" in message and 'pattern "("' in message, message

    # The valid fixture still opens and masks on both paths.
    handle = mask_open(JSON_FIXTURE.read_text(encoding="utf-8"), JSON_ENTRY, JSON_VOCAB)
    try:
        assert any(mask_step(handle, ""))
    finally:
        mask_free(handle)
        _drop_mask_cache(handle)
