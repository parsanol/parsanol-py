"""llguidance ``LLInterpreter`` shape over parsanol (py#198).

Interface-conformance tests that run WITHOUT llguidance or torch: the
method surface of ``llguidance.LLInterpreter`` (llguidance v1.11.0
``python/llguidance/_lib.pyi``): compute_mask / compute_mask_into /
unsafe_compute_mask_ptr / commit_token / validate_tokens_raw /
process_prompt / start_without_prompt / deep_copy / is_accepting /
stop_reason / has_pending_stop. The real-library smokes run when
llguidance (and its torch helper) is installed: the real
``llguidance.torch.fill_next_token_bitmask`` fills a torch bitmask through
our ``unsafe_compute_mask_ptr``, and a real ``llguidance.LLMatcher`` is
compared mask-for-mask against our interpreter on the same Lark grammar.
"""

from __future__ import annotations

import ctypes
import inspect
from pathlib import Path

import pytest

from parsanol import PargArtifact
from parsanol._ffi import mask_available
from parsanol.contrib.structured_output import (
    GrammarSyntaxError,
    ParsanolInterpreter,
    TokenRejectedError,
    lower_grammar,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ISBN = FIXTURES / "constrain_isbn.json"
ISBN_VOCAB = [(1, "ISBN"), (2, " "), (3, ":"), (4, "0"), (5, "9"), (6, "7"),
              (7, "8"), (8, "-"), (9, "X"), (10, "978"), (11, "-0")]

VOCAB = [(0, "a"), (1, "b"), (2, "c"), (3, "ab"), (4, "x")]
LARK = 'start: "a" ("b" | "c")+'


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def bits_of_wire(wire: bytes, vocab_size: int) -> set[int]:
    words = [int.from_bytes(wire[i:i + 4], "little")
             for i in range(0, len(wire), 4)]
    return {token_id for token_id in range(vocab_size)
            if token_id // 32 < len(words)
            and (words[token_id // 32] >> (token_id % 32)) & 1}


def test_protocol_signatures_and_attributes() -> None:
    require_mask()
    expected = {
        "is_accepting": ["self"],
        "stop_reason": ["self"],
        "process_prompt": ["self", "prompt"],
        "start_without_prompt": ["self"],
        "validate_tokens_raw": ["self", "tokens"],
        "compute_mask": ["self"],
        "compute_mask_into": ["self", "trg"],
        "unsafe_compute_mask_ptr": ["self", "trg_pointer", "trg_byte_size"],
        "commit_token": ["self", "sampled_token"],
        "has_pending_stop": ["self"],
        "deep_copy": ["self"],
    }
    constructor = inspect.signature(ParsanolInterpreter.__init__)
    assert list(constructor.parameters)[:7] == [
        "self", "tokenizer", "grammar", "enable_backtrack", "enable_ff_tokens",
        "log_level", "limits"]
    for method, parameters in expected.items():
        signature = inspect.signature(getattr(ParsanolInterpreter, method))
        assert list(signature.parameters) == parameters, method
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        assert interp.log_level == 1
        assert interp.enable_backtrack is True
        assert interp.enable_ff_tokens is True
        assert interp.limits is None
    finally:
        interp.close()


def test_stop_token_id_from_tokenizer_like_object() -> None:
    require_mask()

    class TokenizerStub:
        vocab = VOCAB
        eos_token = 4

    interp = ParsanolInterpreter(TokenizerStub(), 'start: "a" "b"')
    try:
        assert interp.compute_mask()[0] is not None
        # the eos bit (4) is masked before the accepting prefix
        mask, _json = interp.compute_mask()
        assert mask[4] == 0
        assert interp.commit_token(0) == (0, [0])
        assert interp.commit_token(1) == (0, [1])
        mask, _json = interp.compute_mask()
        assert mask[4] == 200, "the eos token is allowed at the accepting prefix"
        assert interp.commit_token(4) == (0, [4])
        assert interp.has_pending_stop() is True
    finally:
        interp.close()


def test_compute_mask_is_byte_per_token() -> None:
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        mask, result = interp.compute_mask()
        assert mask is not None
        assert len(mask) == len(VOCAB)
        assert set(mask) <= {0, 200}
        assert [i for i, value in enumerate(mask) if value] == [0, 3]
        assert result == '{"progress":[],"stop":false,"temperature":1.0}'
        assert interp.commit_token(0) == (0, [0])
        mask, _result = interp.compute_mask()
        assert [i for i, value in enumerate(mask) if value] == [1, 2]
    finally:
        interp.close()


def test_compute_mask_into_writes_the_le_wire() -> None:
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        trg = bytearray(4)
        result = interp.compute_mask_into(trg)
        assert result == '{"progress":[],"stop":false,"temperature":1.0}'
        assert bytes(trg) == interp.mask_wire()
        assert int.from_bytes(trg, "little") == 0b1001
    finally:
        interp.close()


def test_unsafe_compute_mask_ptr_checks_and_write() -> None:
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        buffer = ctypes.create_string_buffer(4)
        address = ctypes.addressof(buffer)
        result = interp.unsafe_compute_mask_ptr(address, 4)
        assert result == '{"progress":[],"stop":false,"temperature":1.0}'
        assert buffer.raw == interp.mask_wire()
        with pytest.raises(ValueError, match="Null pointer"):
            interp.unsafe_compute_mask_ptr(0, 4)
        with pytest.raises(ValueError, match="not aligned"):
            interp.unsafe_compute_mask_ptr(address + 1, 4)
        with pytest.raises(ValueError, match="Invalid buffer size"):
            interp.unsafe_compute_mask_ptr(address, 8)
        with pytest.raises(ValueError, match="Invalid buffer size"):
            interp.unsafe_compute_mask_ptr(address, 0)
        with pytest.raises(TypeError):
            interp.unsafe_compute_mask_ptr("ptr", 4)
    finally:
        interp.close()


def test_commit_token_contract() -> None:
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        with pytest.raises(ValueError, match="sampled_token is required"):
            interp.commit_token(None)
        with pytest.raises(TokenRejectedError):
            interp.commit_token(4)
        assert interp.prefix == ""
        assert interp.commit_token(0) == (0, [0])
        assert interp.prefix == "a"
        assert interp.commit_token(1) == (0, [1])
        assert interp.prefix == "ab"
        assert interp.commit_token(2) == (0, [2])
        assert interp.prefix == "abc"
        assert interp.has_pending_stop() is False
        assert interp.stop_reason() == "NotStopped"
        assert interp.is_accepting() is True
    finally:
        interp.close()


def test_validate_tokens_raw_is_side_effect_free() -> None:
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        before = interp.mask_wire()
        assert interp.validate_tokens_raw([0, 1]) == 2
        assert interp.validate_tokens_raw([4]) == 0
        assert interp.validate_tokens_raw([0, 4]) == 1
        assert interp.validate_tokens_raw([]) == 0
        assert interp.prefix == ""
        assert interp.mask_wire() == before
    finally:
        interp.close()


def test_process_prompt_and_start_without_prompt() -> None:
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        assert interp.process_prompt([7, 8, 9]) == [7, 8, 9]
        assert interp.prefix == "", "the prompt is not grammar input"
        interp.start_without_prompt()
        assert interp.prefix == ""
        assert interp.compute_mask()[0] is not None
    finally:
        interp.close()


def test_deep_copy_is_independent() -> None:
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        assert interp.commit_token(0) == (0, [0])
        clone = interp.deep_copy()
        try:
            assert clone.prefix == "a"
            assert clone.mask_wire() == interp.mask_wire()
            assert clone.commit_token(1) == (0, [1])
            assert clone.prefix == "ab"
            assert interp.prefix == "a", "the copy has its own engine handle"
            assert interp.compute_mask()[1] == '{"progress":[],"stop":false,"temperature":1.0}'
        finally:
            clone.close()
    finally:
        interp.close()


def test_stop_flow_with_eos_token_id() -> None:
    require_mask()
    vocab = [(0, "a"), (1, "b"), (2, "x")]
    interp = ParsanolInterpreter(vocab, 'start: "a" "b"', eos_token_id=2)
    try:
        assert interp.has_pending_stop() is False
        mask, _ = interp.compute_mask()
        assert mask[2] == 0, "eos masked before the prefix is accepting"
        assert interp.is_accepting() is False
        assert interp.commit_token(0) == (0, [0])
        mask, _ = interp.compute_mask()
        assert mask[2] == 0, "eos still masked mid-parse"
        assert interp.commit_token(1) == (0, [1])
        assert interp.is_accepting() is True
        mask, _ = interp.compute_mask()
        assert [i for i, v in enumerate(mask) if v] == [2]
        assert interp.commit_token(2) == (0, [2])
        assert interp.has_pending_stop() is True
        assert interp.stop_reason() == "EndOfSentence"
        assert interp.compute_mask() == (
            None, '{"progress":[],"stop":true,"temperature":1.0}')
        assert interp.commit_token(None) == (0, [])
        trg = bytearray(4)
        assert interp.compute_mask_into(trg) == '{"progress":[],"stop":true,"temperature":1.0}'
        assert bytes(trg) == b"\x00\x00\x00\x00", "compute_mask_into zeroes at stop"
        buffer = ctypes.create_string_buffer(4)
        assert interp.unsafe_compute_mask_ptr(ctypes.addressof(buffer), 4) == (
            '{"progress":[],"stop":true,"temperature":1.0}')
        assert int.from_bytes(buffer.raw, "little") == 1 << 2, "the ptr fill sets eos only"
    finally:
        interp.close()


def test_grammar_input_forms_and_errors() -> None:
    require_mask()
    artifact_text = lower_grammar(LARK)
    lark = ParsanolInterpreter(VOCAB, LARK)
    ebnf = ParsanolInterpreter(VOCAB, 'start ::= "a" ("b" | "c")+')
    artifact = ParsanolInterpreter(VOCAB, artifact_text)
    from_file = ParsanolInterpreter(ISBN_VOCAB, PargArtifact.from_path(ISBN))
    try:
        assert lark.mask_wire() == ebnf.mask_wire() == artifact.mask_wire()
        assert from_file.vocab_size == 12
    finally:
        for interp in (lark, ebnf, artifact, from_file):
            interp.close()
    with pytest.raises(GrammarSyntaxError):
        ParsanolInterpreter(VOCAB, 'start: "a')
    with pytest.raises(TypeError, match="grammar must be"):
        ParsanolInterpreter(VOCAB, 42)
    with pytest.raises(TypeError, match="vocab"):
        ParsanolInterpreter(None, LARK)
    with pytest.raises(TypeError, match="tokenizer argument"):
        ParsanolInterpreter(object(), LARK)


# -- real-library smokes -----------------------------------------------------


def _tiny_ll_tokenizer(tmp_path):
    """A real llguidance.LLTokenizer over a byte-level BPE vocabulary of the
    ISBN test tokens (llguidance's tokenizer JSON reader supports the
    ByteLevel decoder only)."""
    llguidance = pytest.importorskip("llguidance")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, decoders, models

    bytes_to_unicode = {}
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    for byte, codepoint in zip(bs, cs):
        bytes_to_unicode[byte] = chr(codepoint)

    def encode(text: str) -> str:
        return "".join(bytes_to_unicode[byte] for byte in text.encode("utf-8"))

    texts = ["ISBN", " ", ":", "0", "9", "7", "8", "-", "X", "978", "-0"]
    vocab = {"<eos>": 0}
    for index, text in enumerate(texts, start=1):
        vocab[encode(text)] = index
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<eos>"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    ll_tokenizer = llguidance.LLTokenizer(str(path))
    assert ll_tokenizer.eos_token == 0
    assert ll_tokenizer.vocab_size == len(texts) + 1
    vocab_pairs = [(index, ll_tokenizer.decode_str([index]))
                   for index in range(1, ll_tokenizer.vocab_size)]
    assert vocab_pairs == list(enumerate(texts, start=1))
    return llguidance, ll_tokenizer, vocab_pairs


def test_real_llguidance_torch_fill_smoke() -> None:
    torch = pytest.importorskip("torch")
    llg_torch = pytest.importorskip("llguidance.torch")
    require_mask()
    interp = ParsanolInterpreter(VOCAB, LARK)
    try:
        bitmask = llg_torch.allocate_token_bitmask(2, len(VOCAB))
        assert bitmask.dtype == torch.int32
        llg_torch.fill_next_token_bitmask(interp, bitmask, 1)
        assert int(bitmask[1, 0]) == 0b1001, "row 1 holds our mask wire"
        assert int(bitmask[0, 0]) == -1, "row 0 is untouched"
        assert interp.commit_token(0) == (0, [0])
        llg_torch.fill_next_token_bitmask(interp, bitmask, 0)
        assert int(bitmask[0, 0]) == 0b0110, "row 0 holds the mask after 'a'"
    finally:
        interp.close()


def test_real_llguidance_matcher_mask_parity(tmp_path) -> None:
    llguidance, ll_tokenizer, vocab_pairs = _tiny_ll_tokenizer(tmp_path)
    isbn = PargArtifact.from_path(ISBN)
    lark = isbn.export("llguidance").replace("[", "/[").replace("]", "]/")
    interp = ParsanolInterpreter(vocab_pairs, lark, eos_token_id=ll_tokenizer.eos_token)
    matcher = llguidance.LLMatcher(ll_tokenizer, lark)
    try:
        assert matcher.get_error() == ""
        steps = 0
        for _ in range(20):
            ours = bits_of_wire(interp.mask_wire(), ll_tokenizer.vocab_size)
            theirs = bits_of_wire(matcher.compute_bitmask(), ll_tokenizer.vocab_size)
            assert ours <= theirs, (
                f"step {steps} prefix {interp.prefix!r}: ours {sorted(ours)} "
                f"not a subset of llguidance {sorted(theirs)}")
            if steps == 1:
                # after "ISBN": the exact same continuation set
                assert ours == {2, 3}
            shared = sorted(ours & theirs)
            if not shared:
                break
            # keep generating rather than ending at the first accepting prefix
            continuing = [token_id for token_id in shared
                          if token_id != ll_tokenizer.eos_token]
            token_id = continuing[0] if continuing else shared[0]
            interp.commit_token(token_id)
            assert matcher.consume_token(token_id) is True
            assert matcher.get_error() == ""
            steps += 1
            if token_id == ll_tokenizer.eos_token:
                break
        assert steps >= 8
    finally:
        interp.close()
