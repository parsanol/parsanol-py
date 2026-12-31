"""llguidance ``LLInterpreter``-shaped adapter over the parsanol mask wire.

Mirrors ``llguidance.LLInterpreter`` (llguidance v1.11.0,
``python/llguidance/_lib.pyi`` + ``python_ext/src/llinterpreter.rs``), the
grammar interpreter shape guidance's ``TokenParser`` drives:

    compute_mask() -> (bytes | None, str)
        # byte-per-token mask: 200 allowed / 0 not; None at stop
    compute_mask_into(trg: bytearray) -> str      # packed LE u32 words
    unsafe_compute_mask_ptr(ptr: int, nbytes: int) -> str
    commit_token(token: int | None) -> (backtrack: int, tokens: list[int])
    validate_tokens_raw(tokens: list[int]) -> int
    process_prompt(tokens: list[int]) -> list[int]
    start_without_prompt() -> None
    deep_copy() -> ParsanolInterpreter
    is_accepting() -> bool
    stop_reason() -> str
    has_pending_stop() -> bool

Differences forced by the engine's mask ABI, stated plainly:

- the grammar is a PARG artifact (or EBNF/Lark lowered to one), not a
  serialized LLGuidance grammar or Lark string -- ``grammar`` may be any
  of those text forms or a :class:`parsanol.PargArtifact`;
- the ``tokenizer`` argument is the decoded ``(id, text)`` vocabulary
  (parsanol's mask oracle is text-driven, so an ``LLTokenizer``'s token
  strings are not enough; pass ``vocab=`` with a tokenizer-like object);
- the engine's mask ABI has no forced-token stream, so ``backtrack`` is
  always 0 and ``tokens`` is always the committed token alone (no
  fast-forward tokens yet -- parsanol-rs#1229); ``enable_backtrack`` /
  ``enable_ff_tokens`` are accepted for signature parity;
- the stop JSON result carries no parser progress (``"progress": []``),
  and the ``stop`` state is set when a stop token is accepted (or when a
  grammar with no stop token runs out of allowed tokens at an accepting
  prefix).

Public methods return exactly the llguidance types (``str`` JSON results,
``bytes`` masks, tuples). ``llguidance.torch.fill_next_token_bitmask``
accepts this object as its ``interp`` argument (it only needs
``unsafe_compute_mask_ptr``), which the smoke test exercises when torch and
llguidance are installed.
"""

from __future__ import annotations

import ctypes

from ._errors import TokenRejectedError
from ._grammar import lower_grammar
from ._session import ParsanolMaskSession

_STOP_JSON = '{"progress":[],"stop":true,"temperature":1.0}'
_RUN_JSON = '{"progress":[],"stop":false,"temperature":1.0}'


class ParsanolInterpreter:
    """The ``llguidance.LLInterpreter`` surface over a parsanol mask session.

    ``tokenizer`` is the decoded vocabulary as a list of ``(token id,
    text)`` pairs (or an object with a ``.vocab`` attribute / a tokenizer-
    like object when ``vocab=`` is passed); ``grammar`` is a PARG artifact
    envelope, EBNF, or Lark text, or a :class:`parsanol.PargArtifact`.
    ``eos_token_id`` / ``stop_token_ids`` declare the stop tokens: they are
    masked until the prefix parses fully (the accepting state), allowed
    once it does, and committing one stops the interpreter.
    """

    def __init__(self, tokenizer=None, grammar="", enable_backtrack: bool = True,
                 enable_ff_tokens: bool = True, log_level: int = 1, limits=None, *,
                 vocab=None, vocab_size=None, entry: str | None = None,
                 eos_token_id=None, stop_token_ids=None, native_context=None):
        if vocab is None:
            if isinstance(tokenizer, (list, tuple)):
                vocab = tokenizer
            elif tokenizer is not None and getattr(tokenizer, "vocab", None) is not None:
                vocab = tokenizer.vocab
            elif tokenizer is None:
                raise TypeError(
                    "vocab is required: pass the decoded token vocabulary as the "
                    "tokenizer argument (a list of (id, text) pairs) or with vocab=")
            else:
                raise TypeError(
                    "the tokenizer argument must be the decoded (id, text) "
                    "vocabulary (a list of pairs) or an object with a .vocab "
                    "attribute; parsanol's mask oracle is text-driven, so an "
                    "LLTokenizer's token strings are not enough -- pass vocab=")
        if stop_token_ids is None:
            if eos_token_id is None and not isinstance(tokenizer, (list, tuple)):
                eos_token_id = getattr(tokenizer, "eos_token_id", None)
                if eos_token_id is None:
                    eos_token_id = getattr(tokenizer, "eos_token", None)
            if eos_token_id is not None:
                stop_token_ids = {int(eos_token_id)}
        if isinstance(grammar, str):
            artifact_text = lower_grammar(grammar)
        else:
            try:
                artifact_text = grammar.envelope_text
            except AttributeError:
                raise TypeError(
                    "grammar must be a PARG artifact envelope JSON string, an "
                    "EBNF/Lark grammar string, or a PargArtifact, got "
                    f"{type(grammar).__name__}") from None
        self.log_level = log_level
        self.enable_backtrack = bool(enable_backtrack)
        self.enable_ff_tokens = bool(enable_ff_tokens)
        self.limits = limits
        self._started = False
        self._session = ParsanolMaskSession(
            artifact_text, entry, vocab=vocab, vocab_size=vocab_size,
            stop_token_ids=stop_token_ids, native_context=native_context)

    # -- llguidance.LLInterpreter methods ------------------------------------

    def is_accepting(self) -> bool:
        """Whether the parser is in an accepting state (the current prefix
        parses completely)."""
        return self._session.is_accepting()

    def stop_reason(self) -> str:
        """The llguidance stop reason: ``"EndOfSentence"`` when stopped,
        ``"NotStopped"`` otherwise."""
        return "EndOfSentence" if self._session.is_terminated() else "NotStopped"

    def process_prompt(self, prompt) -> list[int]:
        """The prompt is not part of the grammar's input here: the grammar
        starts at the empty prefix, so the prompt is returned unchanged."""
        self._started = True
        return [int(token_id) for token_id in prompt]

    def start_without_prompt(self) -> None:
        """Start the parser without prompt processing (a no-op here: the
        grammar starts at the empty prefix)."""
        self._started = True

    def validate_tokens_raw(self, tokens) -> int:
        """How many of ``tokens`` can be committed in the current state."""
        return len(self._session.validate_tokens(tokens))

    def compute_mask(self):
        """The next-step token mask as one byte per token id (200 allowed,
        0 not) and the JSON result string; ``(None, stop JSON)`` at stop."""
        if self._session.is_terminated():
            return None, _STOP_JSON
        return self._session.byte_mask(), _RUN_JSON

    def compute_mask_into(self, trg: bytearray) -> str:
        """Write the packed little-endian u32-word mask into ``trg`` (as many
        bytes as fit) and return the JSON result string. At stop ``trg`` is
        zeroed, as llguidance does."""
        if not isinstance(trg, (bytearray, memoryview)):
            raise TypeError("compute_mask_into expects a writable bytearray")
        if self._session.is_terminated():
            trg[:] = bytes(len(trg))
        else:
            wire = self._session.mask_wire()
            count = min(len(trg), len(wire))
            if count:
                trg[:count] = wire[:count]
        return _STOP_JSON if self._session.is_terminated() else _RUN_JSON

    def unsafe_compute_mask_ptr(self, trg_pointer: int, trg_byte_size: int) -> str:
        """Write the packed little-endian u32-word mask to raw memory at
        ``trg_pointer`` (4-byte aligned, exactly ``n_words * 4`` bytes) and
        return the JSON result string."""
        if not isinstance(trg_pointer, int) or isinstance(trg_pointer, bool):
            raise TypeError("trg_pointer must be an int")
        if not isinstance(trg_byte_size, int) or isinstance(trg_byte_size, bool):
            raise TypeError("trg_byte_size must be an int")
        if trg_pointer == 0:
            raise ValueError("Null pointer")
        if trg_pointer % 4:
            raise ValueError("Pointer not aligned")
        expected = self._session.row_bytes
        if trg_byte_size != expected:
            raise ValueError("Invalid buffer size")
        wire = self._session.mask_wire()
        ctypes.memmove(trg_pointer, wire, expected)
        return _STOP_JSON if self._session.is_terminated() else _RUN_JSON

    def commit_token(self, sampled_token):
        """Commit the sampled token; returns ``(backtrack, tokens)``.

        The parsanol mask ABI has no forced-token stream, so ``backtrack``
        is 0 and ``tokens`` is ``[sampled_token]``. An already-stopped
        interpreter returns ``(0, [])``; ``None`` is refused while a mask is
        active; a token the mask disallows raises :class:`TokenRejectedError`.
        """
        if self._session.is_terminated():
            return (0, [])
        if sampled_token is None:
            raise ValueError("sampled_token is required when mask was present")
        if isinstance(sampled_token, bool) or not isinstance(sampled_token, int):
            raise TypeError("sampled_token must be an int or None")
        self._session.accept_token(sampled_token)
        return (0, [sampled_token])

    def has_pending_stop(self) -> bool:
        """Whether the next ``compute_mask()`` returns stop (the interpreter
        has terminated)."""
        return self._session.is_terminated()

    def deep_copy(self) -> "ParsanolInterpreter":
        """An independent interpreter at the same state (own engine handle)."""
        other = ParsanolInterpreter.__new__(ParsanolInterpreter)
        other.log_level = self.log_level
        other.enable_backtrack = self.enable_backtrack
        other.enable_ff_tokens = self.enable_ff_tokens
        other.limits = self.limits
        other._started = self._started
        other._session = self._session.clone()
        return other

    # -- parsanol conveniences ----------------------------------------------

    @property
    def prefix(self) -> str:
        """The decoded prefix text of the committed tokens."""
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

    def __enter__(self) -> "ParsanolInterpreter":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (f"ParsanolInterpreter(prefix={self._session.prefix!r}, "
                f"terminated={self._session.is_terminated()})")


__all__ = ["ParsanolInterpreter", "TokenRejectedError"]
