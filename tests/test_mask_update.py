"""Runtime grammar evolution through a live mask session (rs#1231).

`mask_update(handle, artifact_json, entry=None)` re-targets a live mask
session to a new artifact entry over its committed prefix and returns the
next-step mask at that prefix — byte-identical to a fresh `mask_open(new)`
replayed to the committed prefix. The session's vocabulary is retained
across the update. The same pins hold on the compiled binding and the
ctypes path; the fixtures are the runtime-grammar-update scenario's
schema versions (v01 adds the `alpha` tool and the `opt01` field).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from parsanol import ParsanolError, _ffi
from parsanol._ffi import (
    mask_advance,
    mask_available,
    mask_free,
    mask_open,
    mask_step,
    mask_update,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOOL_V00 = FIXTURES / "tool_v00.json"
TOOL_V01 = FIXTURES / "tool_v01.json"
ENTRY = "main"
PREFIX = '{"tool": "search", "args": {"query": "ab'
TOOL_PREFIX = '{"tool": "'


def require_mask() -> None:
    if not mask_available():
        raise AssertionError("the loaded libparsanol lacks the rs#530 mask exports")


def tool_vocab(size: int = 1024) -> list[tuple[int, str]]:
    chars = [chr(b) for b in range(256)]
    extras = [
        '"search"', '"weather"', '"calc"', '"alpha"', '"query"', '"limit"',
        '"opt01"', '"tool"', '"args"', '"alpha', 'lpha"', '"sea', 'rch"',
        '": ', '", ', '123',
        'search"', 'weather"', 'calc"', 'alpha"', 'query"', 'limit"', 'opt01"',
    ]
    fillers: list[str] = []
    while len(chars) + len(extras) + len(fillers) < size:
        fillers.append(f"zz{len(fillers):06d}")
    return [(i, text) for i, text in enumerate(chars + extras + fillers)]


def fresh_mask(artifact: str, vocab: list[tuple[int, str]], prefix: str) -> bytes:
    handle = mask_open(artifact, ENTRY, vocab)
    try:
        return mask_step(handle, prefix)
    finally:
        mask_free(handle)


def allows(wire: bytes, token_id: int) -> bool:
    return (wire[token_id // 8] >> (token_id % 8)) & 1 == 1


def test_mask_update_matches_a_fresh_open_over_the_committed_prefix() -> None:
    require_mask()
    old = TOOL_V00.read_text(encoding="utf-8")
    new = TOOL_V01.read_text(encoding="utf-8")
    vocab = tool_vocab()
    want = fresh_mask(new, vocab, PREFIX)
    handle = mask_open(old, ENTRY, vocab)
    try:
        mask_step(handle, PREFIX)
        got = mask_update(handle, new, ENTRY)
        assert got == want, "the update mask must equal fresh open + prefix replay"
        assert mask_step(handle, PREFIX) == want

        # The updated session keeps stepping like the fresh one.
        fresh = mask_open(new, ENTRY, vocab)
        try:
            assert mask_step(fresh, PREFIX) == want
            for token in ['"', ',', ' ', '"', 'l', 'i', 'm', 'i', 't', '"', ':', ' ']:
                assert mask_advance(handle, token) == mask_advance(fresh, token), token
        finally:
            mask_free(fresh)

        # At the changed point (the next args field's opening quote) the
        # updated session answers the new grammar's wire: the new schema
        # adds the `opt01` field, the old one has no such completion.
        field_prefix = PREFIX + '", "'
        opt01 = next(i for i, text in vocab if text == 'opt01"')
        old_wire = fresh_mask(old, vocab, field_prefix)
        new_wire = fresh_mask(new, vocab, field_prefix)
        assert not allows(old_wire, opt01)
        assert allows(new_wire, opt01)
        assert old_wire != new_wire
        assert mask_step(handle, field_prefix) == new_wire
    finally:
        mask_free(handle)


def test_mask_update_mask_shows_the_added_tool() -> None:
    require_mask()
    old = TOOL_V00.read_text(encoding="utf-8")
    new = TOOL_V01.read_text(encoding="utf-8")
    vocab = tool_vocab()
    alpha = next(i for i, text in vocab if text == 'alpha"')
    handle = mask_open(old, ENTRY, vocab)
    try:
        before = mask_step(handle, TOOL_PREFIX)
        assert not allows(before, alpha), "v00 has no alpha tool"
        after = mask_update(handle, new, ENTRY)
        assert after == fresh_mask(new, vocab, TOOL_PREFIX)
        assert allows(after, alpha), "v01 adds alpha: the mask allows alpha\""
    finally:
        mask_free(handle)


def test_mask_update_refuses_a_rejected_prefix_and_keeps_the_old_grammar() -> None:
    require_mask()
    old = TOOL_V00.read_text(encoding="utf-8")
    new = TOOL_V01.read_text(encoding="utf-8")
    vocab = tool_vocab()
    prefix = '{"tool": "alpha'
    handle = mask_open(new, ENTRY, vocab)
    try:
        before = mask_step(handle, prefix)
        assert any(before), "v01 accepts the prefix"
        with pytest.raises(ParsanolError) as excinfo:
            mask_update(handle, old, ENTRY)
        message = str(excinfo.value)
        assert "byte 10" in message, message
        assert "prefix length 15" in message, message
        # Transactional: the handle stays on v01's grammar.
        assert mask_step(handle, prefix) == before
        # Rewound to a compatible prefix, the same handle updates.
        compatible = '{"tool": "'
        assert mask_step(handle, compatible) == fresh_mask(new, vocab, compatible)
        updated = mask_update(handle, old, ENTRY)
        assert updated == fresh_mask(old, vocab, compatible)
    finally:
        mask_free(handle)


def test_mask_update_uses_the_default_entry_and_the_ctypes_path(monkeypatch) -> None:
    require_mask()
    old = TOOL_V00.read_text(encoding="utf-8")
    new = TOOL_V01.read_text(encoding="utf-8")
    vocab = tool_vocab()
    want = fresh_mask(new, vocab, PREFIX)

    handle = mask_open(old, ENTRY, vocab)
    try:
        mask_step(handle, PREFIX)
        assert mask_update(handle, new) == want, "entry=None uses the default entry"
    finally:
        mask_free(handle)

    with monkeypatch.context() as patch:
        patch.setattr(_ffi, "_native", None)
        handle = mask_open(old, ENTRY, vocab)
        try:
            assert type(handle) is int
            mask_step(handle, PREFIX)
            assert mask_update(handle, new, ENTRY) == want
        finally:
            mask_free(handle)
