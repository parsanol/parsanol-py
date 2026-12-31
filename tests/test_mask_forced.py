"""The forced-token advance step (parsanol-rs#1229).

`mask_advance_forced(handle, token=None, max_forced=256)` appends the
chosen token to the session's own prefix (None = the state at the current
prefix), then appends the tokens the grammar forces — the allowed set's
longest common prefix accumulated state by state and tokenized greedily
as the canonical longest-match tokenization — until the next branching
state or `max_forced` forced tokens. It returns `(mask, forced_ids,
forced_text, truncated)`: the mask wire at the final state (the same bytes
`mask_advance` returns at that prefix), the forced token ids in append
order, the forced text they cover, and whether the run stopped at
`max_forced`.

The pins below run on the ctypes cdylib path
(`parsanol_mask_advance_forced_into`) and, when the compiled binding is
built, hold the compiled path byte-identical to it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from parsanol import _ffi
from parsanol._ffi import (
    mask_advance,
    mask_advance_forced,
    mask_available,
    mask_free,
    mask_open,
    mask_step,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# `ForcedPy` (compiled by the engine's `compile_source`):
#   main = "{" %x22 "n" "a" "m" "e" %x22 ":" " " value "}"
#   value = %x22 "h" "i" %x22 / %x30-39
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

ISBN_FIXTURE = FIXTURES / "constrain_isbn.json"
ISBN_ENTRY = "identifier"
ISBN_VOCAB = [(1, "ISBN"), (2, " "), (3, ":"), (4, "0")]


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def require_forced() -> None:
    require_mask()
    if _ffi._native is None:
        # On the ctypes path the forced entry exists only on an engine that
        # exports parsanol_mask_advance_forced_into.
        try:
            lib = _ffi.load()
        except Exception:  # noqa: BLE001 - no engine in this environment
            pytest.skip("no engine library in this environment")
        if not hasattr(lib, "parsanol_mask_advance_forced_into"):
            pytest.skip("the loaded libparsanol lacks the rs#1229 forced-token ABI")


def allows(wire: bytes, token_id: int) -> bool:
    return bool((wire[token_id // 8] >> (token_id % 8)) & 1)


def reference(artifact: str, entry: str, vocab, prefix: str) -> bytes:
    handle = mask_open(artifact, entry, vocab)
    try:
        return mask_step(handle, prefix)
    finally:
        mask_free(handle)


def test_the_forced_step_reports_the_run_and_matches_the_plain_wire() -> None:
    require_forced()
    artifact = FORCED_FIXTURE.read_text(encoding="utf-8")

    def ref(prefix: str) -> bytes:
        return reference(artifact, FORCED_ENTRY, FORCED_VOCAB, prefix)

    handle = mask_open(artifact, FORCED_ENTRY, FORCED_VOCAB)
    try:
        # From `` the grammar forces `{"name": `: six forced states,
        # tokenized canonically (greedy longest-match: `{`, `"`, `name`,
        # `"`, `:`, ` `) into six tokens, ending at the value branch.
        mask, ids, text, truncated = mask_advance_forced(handle, None, 64)
        assert ids == [1, 2, 3, 2, 4, 5]
        assert text == '{"name": '
        assert truncated is False
        assert mask == ref('{"name": ')
        assert allows(mask, 2) and allows(mask, 8)  # the string or digit value
        assert not allows(mask, 9) and not allows(mask, 1)

        # Maximal: the state after the run is branching, so another forced
        # step appends nothing and the prefix stays.
        mask2, ids2, text2, truncated2 = mask_advance_forced(handle, None, 64)
        assert (ids2, text2, truncated2) == ([], "", False)
        assert mask2 == mask

        # The model samples the digit value: the closing brace is forced.
        mask, ids, text, truncated = mask_advance_forced(handle, "0", 64)
        assert (ids, text, truncated) == ([9], "}", False)
        assert mask == ref('{"name": 0}')
        # The accepting state: nothing more is forced, the mask is unchanged.
        mask2, ids2, text2, truncated2 = mask_advance_forced(handle, None, 64)
        assert (ids2, text2, truncated2) == ([], "", False)
        assert mask2 == mask
    finally:
        mask_free(handle)


def test_the_forced_cap_truncates_and_the_next_call_resumes() -> None:
    require_forced()
    artifact = FORCED_FIXTURE.read_text(encoding="utf-8")

    def ref(prefix: str) -> bytes:
        return reference(artifact, FORCED_ENTRY, FORCED_VOCAB, prefix)

    handle = mask_open(artifact, FORCED_ENTRY, FORCED_VOCAB)
    try:
        mask, ids, text, truncated = mask_advance_forced(handle, None, 3)
        assert ids == [1, 2, 3]
        assert text == '{"name'
        assert truncated is True
        assert mask == ref('{"name')
        mask, ids, text, truncated = mask_advance_forced(handle, None, 64)
        assert ids == [2, 4, 5]
        assert text == '": '
        assert truncated is False
        assert mask == ref('{"name": ')
    finally:
        mask_free(handle)


def test_the_forced_advance_agrees_with_the_plain_advance_chain() -> None:
    require_forced()
    artifact = FORCED_FIXTURE.read_text(encoding="utf-8")
    forced = mask_open(artifact, FORCED_ENTRY, FORCED_VOCAB)
    plain = mask_open(artifact, FORCED_ENTRY, FORCED_VOCAB)
    try:
        # Forced session: run to the value branch, sample the digit, run
        # the forced closing brace.
        mask, ids, text, _ = mask_advance_forced(forced, None, 64)
        plain_wire = mask_step(plain, "")
        for token in ("{", '"', "name", '"', ":", " "):
            plain_wire = mask_advance(plain, token)
        assert mask == plain_wire
        mask, ids, text, _ = mask_advance_forced(forced, "0", 64)
        plain_wire = mask_advance(plain, "0")
        for token in ("}",):
            plain_wire = mask_advance(plain, token)
        assert mask == plain_wire
    finally:
        mask_free(forced)
        mask_free(plain)


def test_a_character_class_edge_stops_the_forced_run() -> None:
    # The ISBN body digits are a grammar character class (%x30-39): the
    # vocabulary trie edge is not a singleton, so the class cannot
    # attribute bytes and the forced step is a plain step (the documented
    # limit). The mask still equals the plain step's wire.
    require_forced()
    artifact = ISBN_FIXTURE.read_text(encoding="utf-8")
    handle = mask_open(artifact, ISBN_ENTRY, ISBN_VOCAB)
    try:
        mask_step(handle, "ISBN:")
        mask, ids, text, truncated = mask_advance_forced(handle, "0", 64)
        assert (ids, text, truncated) == ([], "", False)
        assert allows(mask, 4) and not allows(mask, 2)
        assert mask == reference(artifact, ISBN_ENTRY, ISBN_VOCAB, "ISBN:0")
    finally:
        mask_free(handle)


def test_the_compiled_path_matches_the_ctypes_path(monkeypatch) -> None:
    require_forced()
    if _ffi._native is None:
        pytest.skip("the compiled binding is not built in this install")
    artifact = FORCED_FIXTURE.read_text(encoding="utf-8")
    script = [(None, 64), (None, 64), ("0", 64), (None, 64)]
    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        results = []
        handle = mask_open(artifact, FORCED_ENTRY, FORCED_VOCAB)
        try:
            assert type(handle) is int
            for token, cap in script:
                results.append(mask_advance_forced(handle, token, cap))
        finally:
            mask_free(handle)
    handle = mask_open(artifact, FORCED_ENTRY, FORCED_VOCAB)
    try:
        assert type(handle) is not int, "the compiled MaskSession is expected"
        for (token, cap), expected in zip(script, results):
            assert mask_advance_forced(handle, token, cap) == expected
    finally:
        mask_free(handle)
