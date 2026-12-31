"""Structured-output backend adapters over the parsanol mask ABI.

Three serving surfaces read the same engine mask (``parsanol_mask_open`` /
``mask_step`` / ``mask_advance_into``, rs#530 / rs#1168 -- the llguidance
wire: packed little-endian u32 words, bit i of word i/32 = token i
allowed):

- :mod:`vllm` -- the vLLM v1 ``StructuredOutputBackend`` /
  ``StructuredOutputGrammar`` shape (vLLM v0.36.0
  ``vllm/v1/structured_output/backend_types.py``): ``compile_grammar``,
  request validation, batch-aware per-row ``fill_bitmask``, ``rollback``,
  ``destroy``;
- :mod:`sglang` -- the SGLang ``BaseGrammarBackend`` / ``BaseGrammarObject``
  shape (SGLang v1.0.1 ``base_grammar_backend.py``): ``dispatch_regex`` /
  ``dispatch_ebnf`` / ``dispatch_json``, ``accept_token``,
  ``fill_vocab_mask``, ``copy``;
- :mod:`llguidance` -- the ``llguidance.LLInterpreter`` shape (llguidance
  v1.11.0 ``_lib.pyi``): ``compute_mask`` / ``compute_mask_into`` /
  ``unsafe_compute_mask_ptr`` / ``commit_token`` / ``validate_tokens_raw``.

No serving library (and no torch) is a hard dependency: each module
subclasses the real interface base class when it imports and mirrors the
same shape otherwise; the mask math runs on plain Python lists and
:class:`Bitmask` rows when torch is absent.

Grammar inputs today (``_grammar.py``): a PARG artifact, a regex, EBNF, or
Lark; a JSON Schema lowering hook (``schema_lowering=``) is the seam for
the engine's JSON Schema -> PARG lowering (parsanol-rs#1227).

Example (vLLM shape, no vLLM installed)::

    from parsanol.contrib.structured_output import (
        ParsanolStructuredOutputBackend, StructuredOutputOptions, Bitmask)
    backend = ParsanolStructuredOutputBackend(vocab=[(0, "a"), (1, "b")])
    grammar = backend.compile_grammar(StructuredOutputOptions.GRAMMAR,
                                      'start: "a" "b"')
    mask = Bitmask.allocate(1, 2)
    grammar.fill_bitmask(mask, 0)
    assert grammar.accept_tokens("req-1", [0])       # "a"
    assert mask.is_allowed(0, 0)                     # "b" next
"""

from ._bitmask import Bitmask, fill_row, wire_from_words, words_from_wire
from ._errors import (
    GrammarSyntaxError,
    StructuredOutputError,
    TokenRejectedError,
    UnsupportedGrammarError,
)
from ._grammar import (
    artifact_envelope,
    is_artifact_text,
    lower_choices,
    lower_grammar,
    lower_json_schema,
    lower_regex,
    lower_text_grammar,
)
from ._session import ParsanolMaskSession, normalize_vocab
from .llguidance import ParsanolInterpreter
from .sglang import (
    GrammarRow,
    GrammarStats,
    InvalidGrammarObject,
    ParsanolGrammarBackend,
    ParsanolGrammarObject,
)
from .vllm import (
    ParsanolStructuredOutputBackend,
    ParsanolStructuredOutputGrammar,
    StructuredOutputOptions,
    lower_for_request,
    validate_parsanol_grammar,
    validate_parsanol_request,
)

__all__ = [
    "Bitmask",
    "GrammarRow",
    "GrammarStats",
    "GrammarSyntaxError",
    "InvalidGrammarObject",
    "ParsanolGrammarBackend",
    "ParsanolGrammarObject",
    "ParsanolInterpreter",
    "ParsanolMaskSession",
    "ParsanolStructuredOutputBackend",
    "ParsanolStructuredOutputGrammar",
    "StructuredOutputError",
    "StructuredOutputOptions",
    "TokenRejectedError",
    "UnsupportedGrammarError",
    "artifact_envelope",
    "fill_row",
    "is_artifact_text",
    "lower_choices",
    "lower_for_request",
    "lower_grammar",
    "lower_json_schema",
    "lower_regex",
    "lower_text_grammar",
    "normalize_vocab",
    "validate_parsanol_grammar",
    "validate_parsanol_request",
    "wire_from_words",
    "words_from_wire",
]
