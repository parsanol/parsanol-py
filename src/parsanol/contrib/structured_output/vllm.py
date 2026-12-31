"""vLLM v1 structured-output backend shape over the parsanol mask ABI.

Mirrors the vLLM v1 structured-output protocol as of vLLM v0.36.0
(``vllm/v1/structured_output/backend_types.py``):

    class StructuredOutputGrammar(ABC):
        accept_tokens(request_id: str, tokens: list[int]) -> bool
        validate_tokens(tokens: list[int]) -> list[int]
        rollback(num_tokens: int) -> None
        fill_bitmask(bitmask, batch_index: int) -> None
        is_terminated() -> bool
        reset()

    @dataclass
    class StructuredOutputBackend(ABC):
        vllm_config; tokenizer; vocab_size
        compile_grammar(request_type: StructuredOutputOptions,
                        grammar_spec: str,
                        stop_token_ids: set[int] | None = None)
            -> StructuredOutputGrammar
        destroy()

and the request-validator shape of ``backend_guidance.py``
(``validate_guidance_grammar(sampling_params, tokenizer=None)``), which
vLLM calls on the request path before a backend's ``compile_grammar``.

When vLLM is importable the base classes and ``StructuredOutputOptions``
are vLLM's own; otherwise the same shapes are defined here, so this module
and its tests run without vLLM or torch. ``fill_bitmask`` fills one row
per request of the batch bitmask (a 2-D int32 ``torch.Tensor`` -- vLLM's
and llguidance's own type -- or a pure :class:`Bitmask` / list of rows).

Grammar inputs (see ``_grammar.py``): request type ``GRAMMAR`` accepts a
PARG artifact, EBNF, or Lark; ``REGEX`` lowers a regular expression;
``CHOICE`` lowers a list of choice strings; ``JSON`` / ``JSON_OBJECT``
route through ``schema_lowering`` (the hook for the engine's JSON Schema
-> PARG lowering, parsanol-rs#1227) and raise ``UnsupportedGrammarError``
naming the issue when no hook is supplied; ``STRUCTURAL_TAG`` is refused.
"""

from __future__ import annotations

import abc
import enum

from ..._ffi import ParsanolError
from ...artifact import PargArtifact
from ..._json_lite import dumps
from ._errors import UnsupportedGrammarError
from ._grammar import (
    lower_choices,
    lower_grammar,
    lower_json_schema,
    lower_regex,
)
from ._session import ParsanolMaskSession, normalize_vocab

try:  # pragma: no cover - exercised only where vLLM is installed
    from vllm.v1.structured_output.backend_types import (
        StructuredOutputBackend as _StructuredOutputBackend,
        StructuredOutputGrammar as _StructuredOutputGrammar,
        StructuredOutputOptions,
    )

    VLLM_AVAILABLE = True
except Exception:  # pragma: no cover - the pure-Python protocol shape
    VLLM_AVAILABLE = False

    class StructuredOutputOptions(enum.Enum):  # type: ignore[no-redef]
        """vLLM v0.36.0 ``StructuredOutputOptions`` (``enum.auto``)."""

        JSON = enum.auto()
        JSON_OBJECT = enum.auto()
        REGEX = enum.auto()
        GRAMMAR = enum.auto()
        CHOICE = enum.auto()
        STRUCTURAL_TAG = enum.auto()

    class _StructuredOutputGrammar(abc.ABC):  # type: ignore[no-redef]
        """The vLLM v0.36.0 ``StructuredOutputGrammar`` abstract surface."""

        @abc.abstractmethod
        def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
            """Determines whether the provided tokens are accepted for the
            given request. A false result must leave the grammar state
            unchanged."""

        @abc.abstractmethod
        def validate_tokens(self, tokens: list[int]) -> list[int]:
            """The longest prefix of ``tokens`` the grammar accepts, without
            advancing its state."""

        @abc.abstractmethod
        def rollback(self, num_tokens: int) -> None:
            """Rolls back the grammar state by ``num_tokens`` tokens."""

        @abc.abstractmethod
        def fill_bitmask(self, bitmask, batch_index: int) -> None:
            """Fills the bitmask row for ``batch_index``."""

        @abc.abstractmethod
        def is_terminated(self) -> bool:
            """Whether the structured output process has terminated."""

        @abc.abstractmethod
        def reset(self):
            """Resets the state of the structured output grammar."""

    class _StructuredOutputBackend:  # type: ignore[no-redef]
        """The vLLM v0.36.0 ``StructuredOutputBackend`` surface."""

        def __init__(self, vllm_config=None, tokenizer=None, vocab_size=None):
            self.vllm_config = vllm_config
            self.tokenizer = tokenizer
            self.vocab_size = vocab_size

        def compile_grammar(self, request_type, grammar_spec: str,
                            stop_token_ids: set[int] | None = None):
            raise NotImplementedError

        def destroy(self):
            raise NotImplementedError


def _option_name(request_type) -> str:
    name = getattr(request_type, "name", None)
    if isinstance(name, str):
        return name
    return str(request_type).rsplit(".", 1)[-1].upper()


def lower_for_request(request_type, grammar_spec, *, schema_lowering=None) -> str:
    """Lower one vLLM structured-output request to a PARG artifact text.

    Raises :class:`UnsupportedGrammarError` for a request this build cannot
    lower (JSON/JSON_OBJECT without ``schema_lowering``, STRUCTURAL_TAG)
    and :class:`ValueError` for an unknown request type (vLLM's own
    message).
    """
    name = _option_name(request_type)
    if name == "GRAMMAR":
        return lower_grammar(grammar_spec)
    if name == "REGEX":
        return lower_regex(grammar_spec)
    if name == "CHOICE":
        return lower_choices(grammar_spec)
    if name == "JSON":
        return lower_json_schema(grammar_spec, schema_lowering=schema_lowering)
    if name == "JSON_OBJECT":
        return lower_json_schema('{"type": "object"}', schema_lowering=schema_lowering)
    if name == "STRUCTURAL_TAG":
        raise UnsupportedGrammarError(
            "structural tags need a JSON Schema -> PARG lowering "
            "(parsanol-rs#1227), which this engine build does not ship")
    raise ValueError(f"grammar is not of valid supported types. ({request_type!s})")


def validate_parsanol_request(request_type, grammar_spec, *,
                              schema_lowering=None) -> str:
    """Validate one structured-output request without opening a mask handle.

    Lowers the spec and verifies the resulting artifact loads (checksum and
    envelope checks -- the engine's own artifact load). Returns the PARG
    artifact text; raises :class:`UnsupportedGrammarError` (a ``ValueError``)
    when the request is refused.
    """
    text = lower_for_request(request_type, grammar_spec,
                             schema_lowering=schema_lowering)
    try:
        PargArtifact(text)
    except ParsanolError as error:
        raise UnsupportedGrammarError(str(error)) from error
    return text


class ParsanolStructuredOutputGrammar(_StructuredOutputGrammar):
    """The vLLM ``StructuredOutputGrammar`` over one parsanol mask session.

    One instance per request; owns the request's engine mask handle (free
    it with :meth:`close` or the context manager).
    """

    def __init__(self, session: ParsanolMaskSession):
        self._session = session

    # -- vLLM StructuredOutputGrammar ---------------------------------------

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        return self._session.accept_tokens(tokens)

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        return self._session.validate_tokens(tokens)

    def rollback(self, num_tokens: int) -> None:
        self._session.rollback(num_tokens)

    def fill_bitmask(self, bitmask, batch_index: int) -> None:
        self._session.fill_bitmask(bitmask, batch_index)

    def is_terminated(self) -> bool:
        return self._session.is_terminated()

    def reset(self) -> None:
        self._session.reset()

    # -- parsanol conveniences ----------------------------------------------

    @property
    def prefix(self) -> str:
        """The decoded prefix text of the accepted tokens."""
        return self._session.prefix

    @property
    def vocab_size(self) -> int:
        return self._session.vocab_size

    def mask_wire(self) -> bytes:
        """The effective next-step mask in the llguidance wire format."""
        return self._session.mask_wire()

    def close(self) -> None:
        """Release the engine mask handle. Idempotent."""
        self._session.close()

    def __enter__(self) -> "ParsanolStructuredOutputGrammar":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (f"ParsanolStructuredOutputGrammar(prefix={self._session.prefix!r}, "
                f"terminated={self._session.is_terminated()})")


class ParsanolStructuredOutputBackend(_StructuredOutputBackend):
    """The vLLM ``StructuredOutputBackend`` over parsanol mask sessions.

    ``vllm_config`` and ``tokenizer`` are kept for the protocol shape
    (``GUIDANCE``-backend style); the grammar engine itself needs the
    decoded vocabulary: pass ``vocab=[(token id, decoded text), ...]``
    (required) and, when it differs from the vocabulary's span, the
    model's ``vocab_size``. ``entry`` selects the artifact entry,
    ``native_context`` pins an engine, and ``schema_lowering`` is the hook
    for JSON Schema requests (the engine's lowering, parsanol-rs#1227).
    """

    def __init__(self, vllm_config=None, tokenizer=None, vocab_size=None, *,
                 vocab=None, entry: str | None = None, native_context=None,
                 schema_lowering=None):
        if vocab is None:
            raise ValueError(
                "vocab is required: the decoded (token id, text) vocabulary, "
                "the same contract ParsanolLogitsProcessor takes")
        pairs, resolved_size, _text_of, _stops = normalize_vocab(vocab, vocab_size)
        self.vllm_config = vllm_config
        self.tokenizer = tokenizer
        self.vocab_size = resolved_size
        self.vocab = pairs
        self.entry = entry
        self.native_context = native_context
        self.schema_lowering = schema_lowering
        self._destroyed = False

    def compile_grammar(self, request_type, grammar_spec: str,
                        stop_token_ids: set[int] | None = None
                        ) -> ParsanolStructuredOutputGrammar:
        if self._destroyed:
            raise ParsanolError("the structured-output backend was destroyed")
        artifact_text = lower_for_request(request_type, grammar_spec,
                                          schema_lowering=self.schema_lowering)
        session = ParsanolMaskSession(
            artifact_text, self.entry, vocab=self.vocab,
            vocab_size=self.vocab_size, stop_token_ids=stop_token_ids,
            native_context=self.native_context)
        return ParsanolStructuredOutputGrammar(session)

    def validate_request(self, request_type, grammar_spec: str) -> str:
        """Validate a request the way vLLM's request path does before
        ``compile_grammar``: lower it and verify the artifact loads.
        Returns the PARG artifact text."""
        return validate_parsanol_request(
            request_type, grammar_spec, schema_lowering=self.schema_lowering)

    def destroy(self) -> None:
        """Backend-level cleanup. Each compiled grammar owns its own mask
        handle (freed by its ``close()`` / GC), so the backend holds no
        engine state to release."""
        self._destroyed = True

    def __repr__(self) -> str:
        return (f"ParsanolStructuredOutputBackend(vocab_size={self.vocab_size}, "
                f"entry={self.entry!r})")


def _structured_output_key(params):
    """(request type, grammar spec) of a vLLM ``StructuredOutputsParams``,
    mirroring ``vllm.v1.structured_output.request.get_structured_output_key``."""
    json_spec = getattr(params, "json", None)
    if json_spec is not None:
        if not isinstance(json_spec, str):
            json_spec = dumps(json_spec)
        return StructuredOutputOptions.JSON, json_spec
    if getattr(params, "json_object", None):
        return StructuredOutputOptions.JSON_OBJECT, ""
    regex = getattr(params, "regex", None)
    if regex is not None:
        return StructuredOutputOptions.REGEX, regex
    choice = getattr(params, "choice", None)
    if choice is not None:
        if not isinstance(choice, str):
            choice = dumps(list(choice))
        return StructuredOutputOptions.CHOICE, choice
    grammar = getattr(params, "grammar", None)
    if grammar is not None:
        return StructuredOutputOptions.GRAMMAR, grammar
    structural_tag = getattr(params, "structural_tag", None)
    if structural_tag is not None:
        return StructuredOutputOptions.STRUCTURAL_TAG, structural_tag
    raise ValueError("No valid structured output parameter found")


def validate_parsanol_grammar(sampling_params, tokenizer=None) -> None:
    """Validate that a request's structured output is supported by the
    parsanol adapters (the ``validate_guidance_grammar`` shape).

    Reads ``sampling_params.structured_outputs``; returns silently when it is
    absent or carries no constraint. Raises :class:`UnsupportedGrammarError`
    (a ``ValueError``) when the request cannot be lowered. ``tokenizer`` is
    accepted for signature parity (parsanol's mask is text-driven; the
    vocabulary is the backend's).
    """
    structured = getattr(sampling_params, "structured_outputs", None)
    if structured is None:
        return
    request_type, grammar_spec = _structured_output_key(structured)
    validate_parsanol_request(request_type, grammar_spec)


__all__ = [
    "VLLM_AVAILABLE",
    "StructuredOutputOptions",
    "ParsanolStructuredOutputBackend",
    "ParsanolStructuredOutputGrammar",
    "lower_for_request",
    "validate_parsanol_request",
    "validate_parsanol_grammar",
]
