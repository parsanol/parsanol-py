"""The shared mask session over the engine mask ABI (py#198).

One request's state: the incremental mask advance, validate / accept /
rollback / reset, the stop-token policy, clone, and the per-row bitmask
fills (pure ``Bitmask`` / word-list rows, and torch tensors when torch is
installed). Runs the real engine over lowered artifacts and the isbn
fixture.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from parsanol import PargArtifact
from parsanol._ffi import ParsanolError, mask_available
from parsanol.contrib.structured_output import (
    Bitmask,
    ParsanolMaskSession,
    TokenRejectedError,
    lower_grammar,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ISBN = FIXTURES / "constrain_isbn.json"
ISBN_VOCAB = [(1, "ISBN"), (2, " "), (3, ":"), (4, "0"), (5, "9"), (6, "7"),
              (7, "8"), (8, "-"), (9, "X"), (10, "978"), (11, "-0")]


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def small_session(stop_token_ids=None, vocab=None, grammar='start: "a" "b"'):
    vocab = vocab if vocab is not None else [(0, "a"), (1, "b"), (2, "x")]
    return ParsanolMaskSession(
        lower_grammar(grammar), "main", vocab=vocab,
        stop_token_ids=stop_token_ids)


def allowed(session: ParsanolMaskSession, ids) -> list[int]:
    return [token_id for token_id in ids if session.is_allowed(token_id)]


def test_initial_mask_advance_and_prefix() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "ab")])
    try:
        assert session.vocab_size == 3
        assert session.word_count == 1
        assert session.row_bytes == 4
        assert len(session.mask_wire()) == 4
        assert session.prefix == ""
        assert session.tokens == []
        assert allowed(session, range(3)) == [0, 2], "a or the whole ab"
        assert session.is_terminated() is False
        assert session.accept_token(0) is False
        assert session.prefix == "a"
        assert session.tokens == [0]
        assert allowed(session, range(3)) == [1]
        assert session.is_accepting() is False
        assert session.accept_token(1) is True, "ab completes the grammar"
        assert session.prefix == "ab"
        assert session.is_accepting() is True
        assert session.accept_token(1) is True, "terminated ignores more tokens"
        assert session.is_allowed(99) is False
    finally:
        session.close()


def test_vocab_validation() -> None:
    require_mask()
    text = lower_grammar('start: "a"')
    with pytest.raises(ValueError, match="non-empty"):
        ParsanolMaskSession(text, vocab=[])
    with pytest.raises(ValueError, match="duplicate"):
        ParsanolMaskSession(text, vocab=[(0, "a"), (0, "b")])
    with pytest.raises(TypeError, match="ids must be ints"):
        ParsanolMaskSession(text, vocab=[(True, "a")])
    with pytest.raises(TypeError, match="texts must be str"):
        ParsanolMaskSession(text, vocab=[(0, 1)])
    with pytest.raises(ValueError, match="does not cover"):
        ParsanolMaskSession(text, vocab=[(0, "a"), (5, "b")], vocab_size=3)
    with pytest.raises(ValueError, match="negative"):
        ParsanolMaskSession(text, vocab=[(-1, "a")])
    with pytest.raises(TypeError, match="stop token ids"):
        ParsanolMaskSession(text, vocab=[(0, "a")], stop_token_ids=["x"])


def test_vocab_size_defaults_cover_stop_ids() -> None:
    require_mask()
    session = ParsanolMaskSession(
        lower_grammar('start: "a"'), "main", vocab=[(0, "a")], stop_token_ids={5})
    try:
        assert session.vocab_size == 6, "the EOS id past the vocabulary still fits the row"
        assert session.stop_token_ids == frozenset({5})
    finally:
        session.close()


def test_validate_tokens_is_side_effect_free() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "c")])
    try:
        before = session.mask_wire()
        assert session.validate_tokens([0, 1]) == [0, 1]
        assert session.prefix == ""
        assert session.tokens == []
        assert session.mask_wire() == before, "validation rewinds the engine session"
        assert session.validate_tokens([1]) == [], "b cannot start"
        assert session.validate_tokens([0, 2]) == [0], "accepted prefix stops at c"
        assert session.validate_tokens([]) == []
        assert session.mask_wire() == before
        assert session.accept_tokens([0, 1]) is True
        assert session.prefix == "ab"
    finally:
        session.close()


def test_accept_tokens_rejects_atomically() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "c")])
    try:
        before = session.mask_wire()
        assert session.accept_tokens([0, 2]) is False, "c cannot follow a"
        assert session.prefix == ""
        assert session.tokens == []
        assert session.mask_wire() == before, "a false result leaves the state unchanged"
        assert session.accept_tokens([]) is True
        assert session.accept_tokens([0]) is True
        assert session.prefix == "a"
        assert session.accept_tokens([0]) is False, "a cannot follow a"
        assert session.prefix == "a"
    finally:
        session.close()


def test_rollback_and_reset() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "ab")])
    try:
        assert session.accept_tokens([0, 1]) is True
        assert session.prefix == "ab"
        session.rollback(1)
        assert session.prefix == "a"
        assert session.tokens == [0]
        assert session.is_terminated() is False
        assert allowed(session, range(3)) == [1]
        session.rollback(0)
        assert session.prefix == "a"
        session.rollback(5)  # clamps at the empty prefix
        assert session.prefix == ""
        assert session.tokens == []
        assert allowed(session, range(3)) == [0, 2]
        assert session.accept_tokens([2]) is True
        assert session.is_terminated() is True
        session.reset()
        assert session.is_terminated() is False
        assert session.prefix == ""
        assert allowed(session, range(3)) == [0, 2]
    finally:
        session.close()


def test_clone_is_independent() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "c")],
                            grammar='start: "a" ("b" | "c")+')
    try:
        assert session.accept_tokens([0]) is True
        clone = session.clone()
        try:
            assert clone.prefix == "a"
            assert clone.mask_wire() == session.mask_wire()
            assert clone.accept_token(1) is False  # "ab" does not terminate the grammar
            assert clone.prefix == "ab"
            assert session.prefix == "a", "the clone has its own engine handle"
            assert allowed(session, range(3)) == [1, 2]
            assert allowed(clone, range(3)) == [1, 2]
            clone.rollback(1)
            assert clone.prefix == "a"
            assert clone.mask_wire() == session.mask_wire()
        finally:
            clone.close()
    finally:
        session.close()


def test_byte_mask_matches_the_wire() -> None:
    require_mask()
    session = ParsanolMaskSession(
        PargArtifact.from_path(ISBN).envelope_text, "identifier", vocab=ISBN_VOCAB)
    try:
        for _ in range(4):
            byte_mask = session.byte_mask()
            assert len(byte_mask) == session.vocab_size
            for token_id in range(session.vocab_size):
                assert byte_mask[token_id] in (0, 200)
                assert (byte_mask[token_id] == 200) == session.is_allowed(token_id)
            ids = [token_id for token_id in range(session.vocab_size)
                   if session.is_allowed(token_id)]
            session.accept_token(ids[0])
    finally:
        session.close()


def test_fill_bitmask_rows() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "ab")])
    try:
        bitmask = Bitmask.allocate(3, 3)
        assert bitmask.is_allowed(0, 1), "allocation starts all-allowed (-1)"
        session.fill_bitmask(bitmask, 1)
        assert bitmask.words(1) == [5], "bits 0 and 2 = a and ab"
        assert bitmask.is_allowed(1, 0) and not bitmask.is_allowed(1, 1)
        assert bitmask.is_allowed(0, 1), "other rows are untouched"
        words = [[-1] * 1, [-1] * 1]
        session.fill_bitmask(words, 0)
        assert words[0] == [5]
        assert words[1] == [-1]
        buffers = [bytearray(b"\xff" * 4), bytearray(b"\xff" * 4)]
        session.fill_bitmask(buffers, 1)
        assert bytes(buffers[1]) == session.mask_wire()
        assert bytes(buffers[0]) == b"\xff" * 4
        wider = [[-1, -1, -1]]
        session.fill_bitmask(wider, 0)
        assert wider[0] == [5, 0, 0], "a wider row is zero-padded"
        with pytest.raises(ValueError, match="bytes"):
            session.fill_bitmask([bytearray(2)], 0)
        with pytest.raises(TypeError):
            session.fill_bitmask(["not a row"], 0)
    finally:
        session.close()
    wide = ParsanolMaskSession(lower_grammar('start: "a" "b"'), "main",
                               vocab=[(0, "a"), (1, "b"), (40, "z")])
    try:
        assert wide.word_count == 2
        with pytest.raises(ValueError, match="holds"):
            wide.fill_bitmask([[0]], 0)
    finally:
        wide.close()


def test_fill_bitmask_torch_rows() -> None:
    torch = pytest.importorskip("torch")
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "ab")])
    try:
        bitmask = torch.full((2, 1), -1, dtype=torch.int32)
        session.fill_bitmask(bitmask, 1)
        assert int(bitmask[1, 0]) == 5
        assert int(bitmask[0, 0]) == -1
        with pytest.raises(TypeError, match="int32"):
            session.fill_bitmask(torch.zeros((2, 1), dtype=torch.int64), 0)
        wider = torch.zeros((2, 2), dtype=torch.int32)
        session.fill_bitmask(wider, 0)
        assert wider[0].tolist() == [5, 0], "a wider tensor row is zero-padded"
        assert wider[1].tolist() == [0, 0]
        with pytest.raises(ValueError, match="holds"):
            session.fill_bitmask(torch.zeros((2, 0), dtype=torch.int32), 0)
    finally:
        session.close()


def test_stop_token_masked_until_accepting() -> None:
    require_mask()
    session = small_session(stop_token_ids={2}, vocab=[(0, "a"), (1, "b"), (2, "x")])
    try:
        assert allowed(session, range(3)) == [0], "stop masked at the start"
        assert session.is_accepting() is False
        assert session.accept_tokens([0]) is True
        assert allowed(session, range(3)) == [1], "stop masked mid-parse"
        assert session.is_accepting() is False
        assert session.accept_tokens([1]) is True
        assert session.prefix == "ab"
        assert session.is_accepting() is True
        assert allowed(session, range(3)) == [2], "stop allowed at the accepting prefix"
        assert session.is_terminated() is False
        assert session.accept_token(2) is True
        assert session.is_terminated() is True
        assert session.prefix == "ab", "a stop token does not advance the prefix"
        assert allowed(session, range(3)) == [2], "terminated: stop only"
        assert session.byte_mask() == bytes([0, 0, 200])
        assert session.accept_tokens([0]) is True, "tokens after termination are ignored"
        assert session.validate_tokens([0]) == []
        session.rollback(1)
        assert session.is_terminated() is False
        assert session.prefix == "ab"
        assert allowed(session, range(3)) == [2]
        session.rollback(1)
        assert session.prefix == "a"
        assert allowed(session, range(3)) == [1], "stop masked again"
    finally:
        session.close()


def test_accept_tokens_ignores_tokens_after_a_stop() -> None:
    require_mask()
    session = small_session(stop_token_ids={2}, vocab=[(0, "a"), (1, "b"), (2, "x")])
    try:
        assert session.accept_tokens([0, 1]) is True
        assert session.accept_tokens([2, 0, 0]) is True, "terminates on 2, ignores the rest"
        assert session.is_terminated() is True
        assert session.prefix == "ab"
    finally:
        session.close()


def test_drain_at_accepting_terminates_without_stop_ids() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b")])
    try:
        assert session.accept_tokens([0, 1]) is True
        assert session.is_terminated() is True
        assert session.prefix == "ab"
        assert session.mask_wire() == b"\x00\x00\x00\x00"
        session.rollback(1)
        assert session.is_terminated() is False
        assert allowed(session, range(2)) == [1]
    finally:
        session.close()


def test_multi_byte_token_text() -> None:
    require_mask()
    session = ParsanolMaskSession(
        lower_grammar('start: "a" "é"'), "main",
        vocab=[(0, "a"), (1, "é"), (2, "aé")])
    try:
        assert allowed(session, range(3)) == [0, 2]
        assert session.accept_tokens([0, 1]) is True
        assert session.prefix == "aé"
        assert session.is_accepting() is True
        session.rollback(1)
        assert session.prefix == "a"
        assert allowed(session, range(3)) == [1]
    finally:
        session.close()


def test_rejected_token_raises() -> None:
    require_mask()
    session = small_session(vocab=[(0, "a"), (1, "b"), (2, "c")])
    try:
        with pytest.raises(TokenRejectedError, match="not allowed"):
            session.accept_token(1)
        assert session.prefix == ""
        with pytest.raises(TypeError):
            session.accept_token(True)
    finally:
        session.close()


def test_closed_session_raises_and_close_is_idempotent() -> None:
    require_mask()
    session = small_session()
    session.close()
    session.close()
    assert session.closed is True
    with pytest.raises(ParsanolError, match="closed"):
        session.is_allowed(0)
    with pytest.raises(ParsanolError, match="closed"):
        session.accept_tokens([0])


def test_prag_artifact_input_and_default_entry() -> None:
    require_mask()
    artifact = PargArtifact.from_path(ISBN)
    session = ParsanolMaskSession(artifact, "identifier", vocab=ISBN_VOCAB)
    try:
        assert session.accept_tokens([1]) is True  # "ISBN"
        assert session.prefix == "ISBN"
        assert allowed(session, range(1, 12)) == [2, 3]
    finally:
        session.close()


def test_is_accepting_tracks_the_prefix() -> None:
    require_mask()
    session = ParsanolMaskSession(
        PargArtifact.from_path(ISBN).envelope_text, "identifier", vocab=ISBN_VOCAB)
    try:
        assert session.is_accepting() is False
        assert session.accept_tokens([1, 2, 4]) is True  # "ISBN 0"
        assert session.prefix == "ISBN 0"
        assert session.is_accepting() is True
    finally:
        session.close()
