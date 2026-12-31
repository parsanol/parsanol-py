"""SGLang ``BaseGrammarBackend`` shape over parsanol (py#198).

Interface-conformance tests that run WITHOUT SGLang or torch installed
against the real protocol signatures (SGLang v1.0.1
``python/sglang/srt/constrained/base_grammar_backend.py``): dispatch_json /
dispatch_regex / dispatch_ebnf / dispatch_fallback, the cache + Future
seam, the grammar object's accept_token / try_accept_tokens / rollback /
fill_vocab_mask / allocate_vocab_mask / reset_vocab_mask /
move_vocab_mask / apply_vocab_mask / copy. The torch paths skip when torch
is absent; the real-SGLang smoke runs when SGLang is importable.
"""

from __future__ import annotations

import inspect
from concurrent.futures import Future

import pytest

from parsanol._ffi import mask_available
from parsanol.contrib.structured_output import (
    Bitmask,
    GrammarRow,
    InvalidGrammarObject,
    ParsanolGrammarBackend,
    ParsanolGrammarObject,
    TokenRejectedError,
)
from parsanol.contrib.structured_output import sglang as sglang_module

VOCAB = [(0, "a"), (1, "b"), (2, "c"), (3, "ab"), (4, "x")]
LARK = 'start: "a" ("b" | "c")+'


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def make_backend(**kwargs) -> ParsanolGrammarBackend:
    kwargs.setdefault("vocab", VOCAB)
    return ParsanolGrammarBackend(**kwargs)


def allowed(mask, row: int, vocab_size: int) -> list[int]:
    return [i for i in range(vocab_size) if mask.is_allowed(row, i)]


def test_protocol_shapes_and_signatures() -> None:
    require_mask()
    backend_methods = {
        "dispatch_json": ["self", "key_string"],
        "dispatch_regex": ["self", "key_string"],
        "dispatch_ebnf": ["self", "key_string"],
        "dispatch_structural_tag": ["self", "key_string"],
        "dispatch_fallback": ["self", "key_type", "key_string"],
        "_init_value_dispatch": ["self", "key", "require_reasoning"],
        "get_cached_or_future_value": ["self", "key", "require_reasoning"],
        "set_cache": ["self", "key", "value"],
        "discard_cache": ["self", "key"],
        "reset": ["self"],
    }
    for method, parameters in backend_methods.items():
        signature = inspect.signature(getattr(ParsanolGrammarBackend, method))
        assert list(signature.parameters) == parameters, method
    object_methods = {
        "accept_token": ["self", "token"],
        "try_accept_tokens": ["self", "tokens"],
        "rollback": ["self", "k"],
        "is_terminated": ["self"],
        "allocate_vocab_mask": ["self", "vocab_size", "batch_size", "device"],
        "fill_vocab_mask": ["self", "vocab_mask", "idx"],
        "fill_vocab_mask_batched": ["entries", "vocab_mask"],
        "reset_vocab_mask": ["vocab_mask"],
        "move_vocab_mask": ["vocab_mask", "device"],
        "apply_vocab_mask": ["logits", "vocab_mask"],
        "copy": ["self"],
    }
    for method, parameters in object_methods.items():
        signature = inspect.signature(getattr(ParsanolGrammarObject, method))
        assert list(signature.parameters) == parameters, method
    assert issubclass(ParsanolGrammarBackend, sglang_module._BaseGrammarBackend)
    assert issubclass(ParsanolGrammarObject, sglang_module._BaseGrammarObject)


def test_backend_needs_vocab() -> None:
    require_mask()
    with pytest.raises(ValueError, match="vocab"):
        ParsanolGrammarBackend()
    with pytest.raises(ValueError, match="vocab"):
        ParsanolGrammarBackend(tokenizer=object())


def test_dispatch_seams() -> None:
    require_mask()
    backend = make_backend()
    try:
        regex = backend._init_value_dispatch(("regex", "[0-9]+"), False)
        assert isinstance(regex, ParsanolGrammarObject)
        regex.close()
        ebnf = backend._init_value_dispatch(("ebnf", LARK), False)
        assert isinstance(ebnf, ParsanolGrammarObject)
        ebnf.close()
        full = backend._init_value_dispatch(("full_assistant_ebnf", LARK), False)
        assert isinstance(full, ParsanolGrammarObject)
        full.close()
        rejected_json = backend._init_value_dispatch(
            ("json", '{"type": "object"}'), False)
        assert isinstance(rejected_json, InvalidGrammarObject)
        assert "1227" in rejected_json.error_message
        assert "InvalidGrammarObject" in repr(rejected_json)
        tag = backend._init_value_dispatch(("structural_tag", "{}"), False)
        assert isinstance(tag, InvalidGrammarObject)
        assert "structural" in tag.error_message
        with pytest.raises(ValueError, match="Invalid key_type"):
            backend._init_value_dispatch(("bogus", "x"), False)
        nul = backend._init_value_dispatch(("regex", "a\x00b"), False)
        assert isinstance(nul, InvalidGrammarObject)
        assert "NUL" in nul.error_message
        invalid = backend.dispatch_regex(123)
        assert isinstance(invalid, InvalidGrammarObject)
        unterminated = backend.dispatch_ebnf("[unterminated")
        assert isinstance(unterminated, InvalidGrammarObject)
    finally:
        backend.reset()


def test_schema_lowering_hook_routes_json_dispatch() -> None:
    require_mask()
    from parsanol.contrib.structured_output import lower_grammar

    backend = make_backend(schema_lowering=lambda _text: lower_grammar(LARK))
    try:
        grammar = backend.dispatch_json('{"type": "string"}')
        assert isinstance(grammar, ParsanolGrammarObject)
        grammar.close()
    finally:
        backend.reset()


def test_cache_future_and_copy_independence() -> None:
    require_mask()
    backend = make_backend()
    try:
        key = ("ebnf", LARK)
        value, hit = backend.get_cached_or_future_value(key, False)
        assert hit is False
        assert isinstance(value, Future)
        template = value.result(timeout=120)
        assert isinstance(template, ParsanolGrammarObject)
        backend.set_cache(key, template)
        copied, hit = backend.get_cached_or_future_value(key, False)
        assert hit is True
        assert isinstance(copied, ParsanolGrammarObject)
        assert copied is not template
        try:
            assert copied.prefix == ""
            assert template.accept_token(0) is None
            assert template.prefix == "a"
            assert copied.accept_token(0) is None
            assert copied.accept_token(1) is None
            assert copied.prefix == "ab"
            assert template.prefix == "a", "the copy has its own mask handle"
            template_clone = template.copy()
            try:
                assert template_clone.prefix == "a"
            finally:
                template_clone.close()
        finally:
            copied.close()
            template.close()
        backend.discard_cache(key)
        assert backend.cache_size_bytes == 0
    finally:
        backend.reset()


def test_grammar_object_operations() -> None:
    require_mask()
    backend = make_backend()
    try:
        grammar = backend.dispatch_ebnf(LARK)
        assert isinstance(grammar, ParsanolGrammarObject)
        try:
            mask = Bitmask.allocate(1, len(VOCAB))
            grammar.fill_vocab_mask(mask, 0)
            assert allowed(mask, 0, len(VOCAB)) == [0, 3]
            assert grammar.try_accept_tokens([0, 1]) is True
            assert grammar.prefix == "ab"
            grammar.rollback(1)
            assert grammar.prefix == "a"
            with pytest.raises(TokenRejectedError, match="Tokens not accepted: 4|not allowed"):
                grammar.accept_token(4)
            assert grammar.prefix == "a"
            assert grammar.try_accept_tokens([1, 4]) is False
            assert grammar.prefix == "a", "try_accept_tokens leaves the state untouched"
            assert grammar.is_terminated() is False
            assert grammar.finished is False
        finally:
            grammar.close()
    finally:
        backend.reset()


def test_batched_fill_rows() -> None:
    require_mask()
    backend = make_backend()
    try:
        first = backend.dispatch_ebnf(LARK)
        second = backend.dispatch_ebnf('start: "a" "b"')
        try:
            assert first.try_accept_tokens([0]) is True
            mask = Bitmask.allocate(2, len(VOCAB))
            ParsanolGrammarObject.fill_vocab_mask_batched(
                [GrammarRow(0, first), GrammarRow(1, second)], mask)
            assert allowed(mask, 0, len(VOCAB)) == [1, 2]
            assert allowed(mask, 1, len(VOCAB)) == [0, 3]
        finally:
            first.close()
            second.close()
    finally:
        backend.reset()


def test_allocate_reset_move_and_apply_pure() -> None:
    require_mask()
    backend = make_backend()
    try:
        grammar = backend.dispatch_ebnf(LARK)
        try:
            mask = Bitmask.allocate(2, len(VOCAB))
            grammar.fill_vocab_mask(mask, 1)
            assert allowed(mask, 1, len(VOCAB)) == [0, 3]
            ParsanolGrammarObject.reset_vocab_mask(mask)
            assert allowed(mask, 0, len(VOCAB)) == list(range(len(VOCAB)))
            assert allowed(mask, 1, len(VOCAB)) == list(range(len(VOCAB)))
            # list-of-words and bytearray rows
            word_rows = [[-1], [-1]]
            grammar.fill_vocab_mask(word_rows, 1)
            assert word_rows[1] == [9]
            ParsanolGrammarObject.reset_vocab_mask(word_rows)
            assert word_rows == [[-1], [-1]]
            buffers = [bytearray(b"\xff" * 4), bytearray(b"\xff" * 4)]
            grammar.fill_vocab_mask(buffers, 0)
            ParsanolGrammarObject.reset_vocab_mask(buffers)
            assert bytes(buffers[0]) == b"\xff" * 4
            # apply: bits set at 0 and 3
            mask = Bitmask.allocate(1, len(VOCAB))
            grammar.fill_vocab_mask(mask, 0)
            logits = [[1.0, 2.0, 3.0, 4.0, 5.0]]
            ParsanolGrammarObject.apply_vocab_mask(logits, mask)
            assert logits == [[1.0, float("-inf"), float("-inf"), 4.0, float("-inf")]]
            flat = [1.0, 2.0, 3.0, 4.0, 5.0]
            ParsanolGrammarObject.apply_vocab_mask(flat, mask)
            assert flat == [1.0, float("-inf"), float("-inf"), 4.0, float("-inf")]
            assert ParsanolGrammarObject.move_vocab_mask(mask, "cpu") is mask
            allocated = grammar.allocate_vocab_mask(len(VOCAB), 2, "cpu")
            assert len(allocated) == 2
        finally:
            grammar.close()
    finally:
        backend.reset()


def test_allocate_vocab_mask_rejects_wrong_vocab_size() -> None:
    require_mask()
    backend = make_backend()
    try:
        grammar = backend.dispatch_ebnf(LARK)
        try:
            with pytest.raises(ValueError, match="vocab_size"):
                grammar.allocate_vocab_mask(99, 1, "cpu")
        finally:
            grammar.close()
    finally:
        backend.reset()


def test_apply_vocab_mask_torch_rows() -> None:
    torch = pytest.importorskip("torch")
    require_mask()
    backend = make_backend()
    try:
        grammar = backend.dispatch_ebnf(LARK)
        try:
            mask = torch.full((1, 1), -1, dtype=torch.int32)
            grammar.fill_vocab_mask(mask, 0)
            assert int(mask[0, 0]) == 9
            logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
            ParsanolGrammarObject.apply_vocab_mask(logits, mask)
            assert logits[0, 0].item() == 1.0
            assert logits[0, 1].item() == float("-inf")
            assert logits[0, 3].item() == 4.0
            flat = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
            ParsanolGrammarObject.apply_vocab_mask(flat, mask)
            assert flat[0].item() == 1.0 and flat[1].item() == float("-inf")
            allocated = grammar.allocate_vocab_mask(len(VOCAB), 2, "cpu")
            assert isinstance(allocated, torch.Tensor)
            assert tuple(allocated.shape) == (2, 1)
            assert allocated.dtype == torch.int32
            assert int(allocated[0, 0]) == -1
            assert ParsanolGrammarObject.move_vocab_mask(mask, "cpu") is not None
            ParsanolGrammarObject.reset_vocab_mask(mask)
            assert int(mask[0, 0]) == -1
            with pytest.raises(TypeError, match="int32"):
                ParsanolGrammarObject.reset_vocab_mask(
                    torch.zeros((1, 1), dtype=torch.int64))
        finally:
            grammar.close()
    finally:
        backend.reset()


def test_eos_token_ids_stop_policy() -> None:
    require_mask()
    backend = make_backend(vocab=[(0, "a"), (1, "b"), (2, "x")], eos_token_ids=[2])
    try:
        grammar = backend.dispatch_ebnf('start: "a" "b"')
        try:
            mask = Bitmask.allocate(1, 3)
            grammar.fill_vocab_mask(mask, 0)
            assert allowed(mask, 0, 3) == [0]
            assert grammar.try_accept_tokens([0, 1]) is True
            grammar.fill_vocab_mask(mask, 0)
            assert allowed(mask, 0, 3) == [2]
            grammar.accept_token(2)
            assert grammar.finished is True
            assert grammar.is_terminated() is True
        finally:
            grammar.close()
    finally:
        backend.reset()


def test_real_sglang_smoke() -> None:
    pytest.importorskip("sglang")
    require_mask()
    backend = make_backend()
    try:
        grammar = backend.dispatch_ebnf(LARK)
        assert isinstance(grammar, sglang_module._BaseGrammarObject)
        grammar.close()
    finally:
        backend.reset()
