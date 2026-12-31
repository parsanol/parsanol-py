"""vLLM v1 ``StructuredOutputBackend`` shape over parsanol (py#198).

Interface-conformance tests that run WITHOUT vLLM or torch installed
against the real protocol signatures (vLLM v0.36.0
``vllm/v1/structured_output/backend_types.py``): compile_grammar / validate
request / fill_bitmask / destroy, batch rows, rollback, stop tokens. The
torch-tensor row path skips when torch is absent; the real-vLLM smoke runs
when vLLM is importable.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from parsanol import PargArtifact
from parsanol._ffi import ParsanolError, mask_available
from parsanol.contrib.structured_output import (
    Bitmask,
    GrammarSyntaxError,
    ParsanolStructuredOutputBackend,
    ParsanolStructuredOutputGrammar,
    StructuredOutputOptions,
    UnsupportedGrammarError,
    validate_parsanol_grammar,
)
from parsanol.contrib.structured_output import vllm as vllm_module

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ISBN = FIXTURES / "constrain_isbn.json"

VOCAB = [(0, "a"), (1, "b"), (2, "c"), (3, "ab"), (4, "x")]
LARK = 'start: "a" ("b" | "c")+'


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def make_backend(**kwargs) -> ParsanolStructuredOutputBackend:
    kwargs.setdefault("vocab", VOCAB)
    return ParsanolStructuredOutputBackend(**kwargs)


def test_protocol_options_and_signatures() -> None:
    names = [member.name for member in StructuredOutputOptions]
    assert names == ["JSON", "JSON_OBJECT", "REGEX", "GRAMMAR", "CHOICE",
                     "STRUCTURAL_TAG"]
    compile_sig = inspect.signature(ParsanolStructuredOutputBackend.compile_grammar)
    assert list(compile_sig.parameters) == [
        "self", "request_type", "grammar_spec", "stop_token_ids"]
    assert compile_sig.parameters["stop_token_ids"].default is None
    destroy_sig = inspect.signature(ParsanolStructuredOutputBackend.destroy)
    assert list(destroy_sig.parameters) == ["self"]
    expected = {
        "accept_tokens": ["self", "request_id", "tokens"],
        "validate_tokens": ["self", "tokens"],
        "rollback": ["self", "num_tokens"],
        "fill_bitmask": ["self", "bitmask", "batch_index"],
        "is_terminated": ["self"],
        "reset": ["self"],
    }
    for method, parameters in expected.items():
        signature = inspect.signature(getattr(ParsanolStructuredOutputGrammar, method))
        assert list(signature.parameters) == parameters, method
    if vllm_module.VLLM_AVAILABLE:  # pragma: no cover - needs vLLM
        from vllm.v1.structured_output.backend_types import (
            StructuredOutputBackend,
            StructuredOutputGrammar,
        )

        assert issubclass(ParsanolStructuredOutputBackend, StructuredOutputBackend)
        assert issubclass(ParsanolStructuredOutputGrammar, StructuredOutputGrammar)
    else:
        assert issubclass(ParsanolStructuredOutputBackend,
                          vllm_module._StructuredOutputBackend)
        assert issubclass(ParsanolStructuredOutputGrammar,
                          vllm_module._StructuredOutputGrammar)


def test_backend_requires_vocab() -> None:
    require_mask()
    with pytest.raises(ValueError, match="vocab is required"):
        ParsanolStructuredOutputBackend()


def test_compile_grammar_request_types() -> None:
    require_mask()
    backend = make_backend()
    try:
        # GRAMMAR: Lark text, EBNF text, and a PARG artifact
        for spec in (LARK, 'start ::= "a" ("b" | "c")+',
                     PargArtifact.from_path(ISBN).envelope_text):
            grammar = backend.compile_grammar(StructuredOutputOptions.GRAMMAR, spec)
            try:
                assert isinstance(grammar, ParsanolStructuredOutputGrammar)
                assert grammar.is_terminated() is False
            finally:
                grammar.close()
        # REGEX
        grammar = backend.compile_grammar(StructuredOutputOptions.REGEX, "[0-9]+")
        try:
            mask = Bitmask.allocate(1, len(VOCAB))
            grammar.fill_bitmask(mask, 0)
            assert not mask.is_allowed(0, 0), "a is not a digit"
            assert grammar.accept_tokens("req", [0]) is False
        finally:
            grammar.close()
        # CHOICE
        grammar = backend.compile_grammar(StructuredOutputOptions.CHOICE, '["a", "b"]')
        try:
            mask = Bitmask.allocate(1, len(VOCAB))
            grammar.fill_bitmask(mask, 0)
            assert mask.is_allowed(0, 0) and mask.is_allowed(0, 1)
            assert not mask.is_allowed(0, 2)
        finally:
            grammar.close()
        # JSON / JSON_OBJECT need the engine lowering or a hook
        with pytest.raises(UnsupportedGrammarError, match="1227"):
            backend.compile_grammar(StructuredOutputOptions.JSON, '{"type": "string"}')
        with pytest.raises(UnsupportedGrammarError, match="1227"):
            backend.compile_grammar(StructuredOutputOptions.JSON_OBJECT, "")
        with pytest.raises(UnsupportedGrammarError, match="structural"):
            backend.compile_grammar(StructuredOutputOptions.STRUCTURAL_TAG, "{}")
        with pytest.raises(ValueError, match="not of valid supported types"):
            backend.compile_grammar("NOT_AN_OPTION", "x")
    finally:
        backend.destroy()


def test_schema_lowering_hook_routes_json_requests() -> None:
    require_mask()
    from parsanol.contrib.structured_output import lower_grammar

    seen = []

    def hook(schema_text: str) -> str:
        seen.append(schema_text)
        return lower_grammar(LARK)

    backend = make_backend(schema_lowering=hook)
    try:
        grammar = backend.compile_grammar(StructuredOutputOptions.JSON, '{"type": "string"}')
        grammar.close()
        grammar = backend.compile_grammar(StructuredOutputOptions.JSON_OBJECT, "")
        grammar.close()
        assert seen == ['{"type": "string"}', '{"type": "object"}']
        assert backend.validate_request(
            StructuredOutputOptions.JSON, '{"type": "string"}')
    finally:
        backend.destroy()


def test_validate_request_and_destroy() -> None:
    require_mask()
    backend = make_backend()
    text = backend.validate_request(StructuredOutputOptions.GRAMMAR, LARK)
    assert PargArtifact(text)
    with pytest.raises(UnsupportedGrammarError, match="1227"):
        backend.validate_request(StructuredOutputOptions.JSON, "{}")
    with pytest.raises(GrammarSyntaxError):
        backend.validate_request(StructuredOutputOptions.GRAMMAR, 'start: "a')
    grammar = backend.compile_grammar(StructuredOutputOptions.GRAMMAR, LARK)
    grammar.close()
    backend.destroy()
    with pytest.raises(ParsanolError, match="destroyed"):
        backend.compile_grammar(StructuredOutputOptions.GRAMMAR, LARK)


def test_grammar_lifecycle_and_batch_rows() -> None:
    require_mask()
    backend = make_backend()
    try:
        first = backend.compile_grammar(StructuredOutputOptions.GRAMMAR, LARK)
        second = backend.compile_grammar(StructuredOutputOptions.GRAMMAR, LARK)
        try:
            bitmask = Bitmask.allocate(2, len(VOCAB))
            first.fill_bitmask(bitmask, 0)
            assert [i for i in range(5) if bitmask.is_allowed(0, i)] == [0, 3]
            first.fill_bitmask(bitmask, 0)
            assert first.accept_tokens("req-1", [0]) is True
            assert first.prefix == "a"
            first.fill_bitmask(bitmask, 0)
            assert [i for i in range(5) if bitmask.is_allowed(0, i)] == [1, 2]
            second.fill_bitmask(bitmask, 1)
            assert [i for i in range(5) if bitmask.is_allowed(1, i)] == [0, 3]
            assert first.validate_tokens([1]) == [1]
            assert first.validate_tokens([]) == []
            first.rollback(1)
            assert first.prefix == ""
            assert first.accept_tokens("req-1", [0, 1, 2]) is True
            assert first.prefix == "abc"
            first.reset()
            assert first.prefix == ""
            assert first.is_terminated() is False
            assert second.prefix == "", "rows share no state"
        finally:
            first.close()
            second.close()
    finally:
        backend.destroy()


def test_stop_token_ids_via_compile_grammar() -> None:
    require_mask()
    backend = make_backend(vocab=[(0, "a"), (1, "b"), (2, "x")])
    try:
        grammar = backend.compile_grammar(
            StructuredOutputOptions.GRAMMAR, 'start: "a" "b"',
            stop_token_ids={2})
        try:
            bitmask = Bitmask.allocate(1, 3)
            grammar.fill_bitmask(bitmask, 0)
            assert not bitmask.is_allowed(0, 2), "stop masked before accepting"
            assert grammar.accept_tokens("req", [0, 1]) is True
            grammar.fill_bitmask(bitmask, 0)
            assert bitmask.is_allowed(0, 2), "stop allowed at the accepting prefix"
            assert grammar.is_terminated() is False
            assert grammar.accept_tokens("req", [2]) is True
            assert grammar.is_terminated() is True
            grammar.fill_bitmask(bitmask, 0)
            assert [i for i in range(3) if bitmask.is_allowed(0, i)] == [2]
            grammar.rollback(1)
            assert grammar.is_terminated() is False
        finally:
            grammar.close()
    finally:
        backend.destroy()


def test_fill_bitmask_torch_rows() -> None:
    torch = pytest.importorskip("torch")
    require_mask()
    backend = make_backend()
    try:
        grammar = backend.compile_grammar(StructuredOutputOptions.GRAMMAR, LARK)
        try:
            bitmask = torch.full((2, 1), -1, dtype=torch.int32)
            grammar.fill_bitmask(bitmask, 1)
            assert int(bitmask[1, 0]) == 0b1001
            assert int(bitmask[0, 0]) == -1
            with pytest.raises(TypeError, match="int32"):
                grammar.fill_bitmask(torch.zeros((2, 1), dtype=torch.int64), 0)
        finally:
            grammar.close()
    finally:
        backend.destroy()


def _params(**fields):
    defaults = dict(json=None, json_object=None, regex=None, choice=None,
                    grammar=None, structural_tag=None)
    defaults.update(fields)
    return SimpleNamespace(structured_outputs=SimpleNamespace(**defaults))


def test_validate_parsanol_grammar_module_function() -> None:
    require_mask()
    validate_parsanol_grammar(SimpleNamespace(structured_outputs=None))
    validate_parsanol_grammar(_params(regex="[0-9]+"))
    validate_parsanol_grammar(_params(grammar=LARK))
    validate_parsanol_grammar(_params(grammar=PargArtifact.from_path(ISBN).envelope_text))
    validate_parsanol_grammar(_params(choice=["a", "b"]))
    with pytest.raises(UnsupportedGrammarError, match="1227"):
        validate_parsanol_grammar(_params(json='{"type": "string"}'))
    with pytest.raises(UnsupportedGrammarError, match="1227"):
        validate_parsanol_grammar(_params(json_object=True))
    with pytest.raises(UnsupportedGrammarError, match="structural"):
        validate_parsanol_grammar(_params(structural_tag="{}"))
    with pytest.raises(GrammarSyntaxError):
        validate_parsanol_grammar(_params(grammar='start: "a'))
    with pytest.raises(ValueError, match="No valid structured output"):
        validate_parsanol_grammar(_params())


def test_real_vllm_smoke() -> None:
    vllm = pytest.importorskip("vllm")  # noqa: F841
    require_mask()
    from vllm.v1.structured_output.backend_types import StructuredOutputOptions as RealOptions

    backend = make_backend()
    try:
        grammar = backend.compile_grammar(RealOptions.GRAMMAR, LARK)
        try:
            assert isinstance(grammar, vllm_module._StructuredOutputGrammar)
            bitmask = Bitmask.allocate(1, len(VOCAB))
            grammar.fill_bitmask(bitmask, 0)
            assert bitmask.is_allowed(0, 0)
        finally:
            grammar.close()
    finally:
        backend.destroy()
