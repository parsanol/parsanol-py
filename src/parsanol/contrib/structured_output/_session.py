"""One request's constrained-decoding state over the engine mask ABI.

:class:`ParsanolMaskSession` owns one engine mask handle
(``parsanol_mask_open``, rs#530) over a verified PARG artifact and a
decoded tokenizer vocabulary, and tracks the request's state the way the
serving backends expect:

- the consumed token history and its decoded prefix text;
- the current next-step mask (the engine's llguidance wire: packed
  little-endian u32 words, bit i of word i/32 = token i allowed),
  recomputed incrementally with ``mask_advance_into`` (rs#1168) so a step
  is flat in the prefix length;
- ``validate_tokens`` / ``accept_tokens`` / ``rollback`` / ``reset`` with
  the serving contract: a rejected token list leaves the state untouched;
- the stop-token policy: ``stop_token_ids`` are masked until the prefix
  parses fully (the accepting state) and allowed once it does; accepting
  a stop token ends the grammar (``is_terminated()``). A grammar with no
  stop ids that runs out of allowed tokens at an accepting prefix is
  terminated too;
- per-row bitmask fills, batch aware (row ``index`` of a
  :class:`Bitmask` / list of rows / torch int32 tensor).

The session is not thread-safe: one request, one thread (the vLLM and
SGLang request paths are single-threaded per request; concurrent requests
open concurrent sessions).
"""

from __future__ import annotations

from ..._ffi import (
    ParsanolError,
    mask_advance,
    mask_available,
    mask_free,
    mask_open,
    mask_step,
)
from ...artifact import PargArtifact, ParseFailed
from ._bitmask import _bit_allowed, _set_bit, fill_row
from ._errors import TokenRejectedError


def normalize_vocab(vocab, vocab_size=None, stop_token_ids=None):
    """Validate a decoded vocabulary and the mask row geometry.

    ``vocab`` is a non-empty list of ``(token id, decoded text)`` pairs --
    the same contract ``parsanol.contrib.vllm.ParsanolLogitsProcessor``
    takes. Returns ``(pairs, vocab_size, text_of, stop_ids)``: the pairs
    with int ids and str texts in input order, the declared vocabulary
    size (the row width is ``(vocab_size + 31) // 32`` u32 words), the
    id -> text map, and the stop ids clipped to the row (an id at or past
    ``vocab_size`` can never be sampled, so it is ignored).

    When ``vocab_size`` is None it is sized to cover the largest vocab id
    and any stop id (so an EOS id just past the vocabulary still fits the
    row).
    """
    if not vocab:
        raise ValueError("vocab must be a non-empty list of (id, text) pairs")
    pairs: list[tuple[int, str]] = []
    text_of: dict[int, str] = {}
    for entry in vocab:
        try:
            token_id, text = entry
        except (TypeError, ValueError):
            raise ValueError(
                "vocab must be a non-empty list of (id, text) pairs") from None
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("vocab ids must be ints")
        if token_id < 0:
            raise ValueError(f"vocab id {token_id} is negative")
        if token_id in text_of:
            raise ValueError(f"duplicate token id {token_id} in vocab")
        if not isinstance(text, str):
            raise TypeError("vocab texts must be str")
        text_of[token_id] = text
        pairs.append((token_id, text))
    stops: list[int] = []
    for raw in stop_token_ids or ():
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError("stop token ids must be ints")
        if raw < 0:
            raise ValueError(f"stop token id {raw} is negative")
        stops.append(raw)
    stops = sorted(set(stops))
    largest = max(text_of)
    if stops:
        largest = max(largest, stops[-1])
    if vocab_size is None:
        vocab_size = largest + 1
    else:
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive int")
        if vocab_size <= max(text_of):
            raise ValueError(
                f"vocab_size {vocab_size} does not cover the largest token id "
                f"{max(text_of)}")
    row_stops = frozenset(t for t in stops if t < vocab_size)
    return pairs, vocab_size, text_of, row_stops


def _advance_wire(handle, text: str, context) -> bytes:
    """The incremental advance: one token's text appended, next wire out.
    The context keyword is only passed when an explicit context is pinned."""
    if context is None:
        return mask_advance(handle, text)
    return mask_advance(handle, text, context=context)


def _step_wire(handle, data: bytes, context) -> bytes:
    """The whole-prefix step (and the rewind), one wire out."""
    if context is None:
        return mask_step(handle, data)
    return mask_step(handle, data, context=context)


class ParsanolMaskSession:
    """The mask state for one constrained-generation request.

    ``artifact`` is a PARG artifact envelope (JSON text) or a
    :class:`parsanol.PargArtifact`; ``entry`` selects its entry (None =
    the default entry). ``vocab`` is the decoded ``(id, text)``
    vocabulary; ``vocab_size`` the model's vocabulary size (None sizes to
    the vocabulary). ``stop_token_ids`` are the request's EOS and user
    stop ids (see the module docstring for the policy).
    """

    def __init__(self, artifact, entry: str | None = None, *, vocab,
                 vocab_size: int | None = None, stop_token_ids=None,
                 native_context=None):
        if not mask_available(context=native_context):
            raise ParsanolError(
                "the loaded libparsanol lacks parsanol_mask_open (rs#530 mask ABI)")
        if isinstance(artifact, PargArtifact):
            artifact_text = artifact.envelope_text
        elif isinstance(artifact, str):
            artifact_text = artifact
        else:
            raise TypeError(
                "artifact must be a PARSANOL artifact envelope JSON string or "
                f"a PargArtifact, got {type(artifact).__name__}")
        pairs, vocab_size, text_of, stop_ids = normalize_vocab(
            vocab, vocab_size, stop_token_ids)
        self._context = native_context
        self._artifact_text = artifact_text
        self._entry = entry
        self._artifact_obj: PargArtifact | None = None
        self._vocab_list = pairs
        self._vocab_size = vocab_size
        self._text_of = text_of
        self._stop_ids = stop_ids
        self._word_count = (vocab_size + 31) // 32
        self._row_bytes = self._word_count * 4
        self._tokens: list[int] = []
        self._prefix = ""
        self._prefix_bytes = b""
        self._terminated = False
        self._stop_token: int | None = None
        self._accepting_cache: bool | None = None
        self._effective_cache: bytes | None = None
        self._closed = False
        self._handle = mask_open(artifact_text, entry=entry, vocab=pairs,
                                 context=native_context)
        try:
            self._mask = _step_wire(self._handle, b"", native_context)
            if (not self._stop_ids and not self._terminated
                    and not any(self._mask) and self.is_accepting()):
                # the empty prefix already completes the grammar and allows
                # no token: the grammar is done before it began
                self._terminated = True
        except Exception:
            mask_free(self._handle, context=native_context)
            self._handle = 0
            self._closed = True
            raise

    # -- read-only state -----------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def word_count(self) -> int:
        return self._word_count

    @property
    def row_bytes(self) -> int:
        return self._row_bytes

    @property
    def prefix(self) -> str:
        """The decoded prefix text of the consumed tokens."""
        return self._prefix

    @property
    def tokens(self) -> list[int]:
        """The consumed token ids (a copy)."""
        return list(self._tokens)

    @property
    def stop_token_ids(self) -> frozenset[int]:
        return self._stop_ids

    @property
    def closed(self) -> bool:
        return self._closed

    def raw_wire(self) -> bytes:
        """The engine's next-step wire at the current prefix, before the
        row padding and the stop-token policy."""
        self._check_open()
        return self._mask

    def mask_wire(self) -> bytes:
        """The effective next-step wire: the engine mask padded to
        ``row_bytes`` with the stop-token policy applied."""
        self._check_open()
        if self._effective_cache is None:
            self._effective_cache = self._compute_effective(self._mask, self._prefix)
        return self._effective_cache

    def is_allowed(self, token_id: int) -> bool:
        """Whether ``token_id`` is allowed by the effective current mask."""
        self._check_open()
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("token ids must be ints")
        return _bit_allowed(self.mask_wire(), token_id, self._vocab_size)

    def is_terminated(self) -> bool:
        """Whether the grammar has ended (a stop token was accepted, or --
        with no stop ids -- the mask drained at an accepting prefix)."""
        return self._terminated

    def is_accepting(self) -> bool:
        """Whether the current prefix is a complete parse of the artifact
        entry (the grammar's accepting state)."""
        return self._accepting_for(self._prefix)

    def byte_mask(self) -> bytes:
        """The effective mask as one byte per token id: 200 allowed, 0 not
        (the ``llguidance.LLInterpreter.compute_mask`` shape)."""
        self._check_open()
        wire = self.mask_wire()
        out = bytearray(self._vocab_size)
        word_count = self._word_count
        for word_index in range(word_count):
            base = word_index * 4
            word = int.from_bytes(wire[base:base + 4], "little")
            while word:
                lowest = word & -word
                bit = lowest.bit_length() - 1
                token_id = word_index * 32 + bit
                if token_id < self._vocab_size:
                    out[token_id] = 200
                word ^= lowest
        return bytes(out)

    # -- mutation ------------------------------------------------------------

    def accept_token(self, token_id: int) -> bool:
        """Consume one token id the current mask allows.

        Returns True when the grammar terminated (on this token or
        earlier). Raises :class:`TokenRejectedError` when the mask
        disallows the token (the state is unchanged)."""
        self._check_open()
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError("token ids must be ints")
        if self._terminated:
            return True
        if not _bit_allowed(self.mask_wire(), token_id, self._vocab_size):
            raise TokenRejectedError(
                f"token {token_id} is not allowed by the grammar at this prefix")
        self._consume(token_id)
        return self._terminated

    def validate_tokens(self, tokens) -> list[int]:
        """The longest prefix of ``tokens`` the grammar allows in sequence
        from the current state. The state is unchanged.

        A stop token that the mask allows ends the prefix list (nothing
        follows a terminated grammar). The engine handle is walked forward
        and rewound to the session's prefix before returning.
        """
        accepted, _terminated = self._validate(tokens)
        return accepted

    def accept_tokens(self, tokens) -> bool:
        """Consume ``tokens`` if the grammar allows every one of them (in
        sequence); otherwise return False and leave the state unchanged
        (the vLLM ``StructuredOutputGrammar.accept_tokens`` contract).

        Tokens after an accepted stop token are ignored once the grammar
        terminated (the xgrammar contract).
        """
        self._check_open()
        token_list: list[int] = []
        for token in tokens:
            if isinstance(token, bool) or not isinstance(token, int):
                raise TypeError("token ids must be ints")
            token_list.append(token)
        if not token_list or self._terminated:
            return True
        if len(token_list) == 1:
            # the serving loop's common case: one sampled token per step.
            # Validating a single token is its bit in the current mask; the
            # consume is one incremental engine advance.
            token_id = token_list[0]
            if not _bit_allowed(self.mask_wire(), token_id, self._vocab_size):
                return False
            if token_id not in self._stop_ids and token_id not in self._text_of:
                return False
            self._consume(token_id)
            return True
        accepted, terminated = self._validate(token_list)
        if not terminated and len(accepted) != len(token_list):
            return False
        for token_id in accepted:
            if self._consume(token_id):
                break
        return True

    def rollback(self, num_tokens: int) -> None:
        """Rewind ``num_tokens`` consumed tokens (a stop token the grammar
        ended on counts as one), rewinding the engine session to the
        shortened prefix."""
        self._check_open()
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int):
            raise TypeError("num_tokens must be an int")
        count = num_tokens
        if count <= 0:
            return
        if self._terminated:
            self._terminated = False
            if self._stop_token is not None:
                self._stop_token = None
                count -= 1
                if count <= 0:
                    self._invalidate()
                    return
        count = min(count, len(self._tokens))
        if count == 0:
            self._invalidate()
            return
        del self._tokens[-count:]
        self._prefix = "".join(self._text_of[token_id] for token_id in self._tokens)
        self._prefix_bytes = self._prefix.encode("utf-8")
        self._mask = _step_wire(self._handle, self._prefix_bytes, self._context)
        self._invalidate()

    def reset(self) -> None:
        """Return to the empty prefix (the grammar's initial state)."""
        self._check_open()
        self._tokens.clear()
        self._prefix = ""
        self._prefix_bytes = b""
        self._mask = _step_wire(self._handle, b"", self._context)
        self._terminated = False
        self._stop_token = None
        self._invalidate()

    def fill_bitmask(self, bitmask, index: int = 0) -> None:
        """Write the effective mask into row ``index`` of ``bitmask``.

        ``bitmask`` is a :class:`Bitmask`, a list of ``list[int]`` or
        ``bytearray`` rows, or a 2-D ``int32`` ``torch.Tensor``."""
        self._check_open()
        fill_row(bitmask, index, self.mask_wire())

    def clone(self) -> "ParsanolMaskSession":
        """An independent session at the same state (own engine handle)."""
        self._check_open()
        other = ParsanolMaskSession.__new__(ParsanolMaskSession)
        other._context = self._context
        other._artifact_text = self._artifact_text
        other._entry = self._entry
        other._artifact_obj = self._artifact_obj
        other._vocab_list = list(self._vocab_list)
        other._vocab_size = self._vocab_size
        other._text_of = self._text_of
        other._stop_ids = self._stop_ids
        other._word_count = self._word_count
        other._row_bytes = self._row_bytes
        other._tokens = list(self._tokens)
        other._prefix = self._prefix
        other._prefix_bytes = self._prefix_bytes
        other._terminated = self._terminated
        other._stop_token = self._stop_token
        other._accepting_cache = self._accepting_cache
        other._effective_cache = self._effective_cache
        other._closed = False
        other._handle = mask_open(self._artifact_text, entry=self._entry,
                                  vocab=self._vocab_list, context=self._context)
        try:
            other._mask = _step_wire(other._handle, self._prefix_bytes, self._context)
        except Exception:
            mask_free(other._handle, context=self._context)
            other._handle = 0
            other._closed = True
            raise
        return other

    def close(self) -> None:
        """Release the engine mask handle. Idempotent; further use raises."""
        handle, self._handle = getattr(self, "_handle", 0), 0
        self._closed = True
        if handle:
            mask_free(handle, context=getattr(self, "_context", None))

    def __enter__(self) -> "ParsanolMaskSession":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    # -- internals -----------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise ParsanolError("the mask session is closed")

    def _invalidate(self) -> None:
        self._accepting_cache = None
        self._effective_cache = None

    def _artifact_for_acceptance(self) -> PargArtifact:
        artifact = self._artifact_obj
        if artifact is None:
            artifact = PargArtifact(self._artifact_text, native_context=self._context)
            self._artifact_obj = artifact
        return artifact

    def _parse_succeeds(self, text: str) -> bool:
        try:
            self._artifact_for_acceptance().parse(text, self._entry)
            return True
        except ParseFailed:
            return False

    def _accepting_for(self, prefix_text: str) -> bool:
        if prefix_text == self._prefix:
            cached = self._accepting_cache
            if cached is not None:
                return cached
            result = self._parse_succeeds(prefix_text)
            self._accepting_cache = result
            return result
        return self._parse_succeeds(prefix_text)

    def _compute_effective(self, raw: bytes, prefix_text: str) -> bytes:
        target = self._row_bytes
        if self._terminated:
            buf = bytearray(target)
            for token_id in self._stop_ids:
                _set_bit(buf, token_id, self._vocab_size, True)
            return bytes(buf)
        if len(raw) == target:
            wire = raw
        elif len(raw) < target:
            wire = raw + bytes(target - len(raw))
        else:
            raise ParsanolError(
                f"the engine mask wire ({len(raw)} bytes) exceeds the vocabulary "
                f"row ({target} bytes)")
        if not self._stop_ids:
            return wire
        accepting = self._accepting_for(prefix_text)
        buf = bytearray(wire)
        for token_id in self._stop_ids:
            _set_bit(buf, token_id, self._vocab_size, accepting)
        return bytes(buf)

    def _drains_at_accepting(self, raw: bytes, prefix_text: str) -> bool:
        """A grammar with no stop ids whose mask drained at an accepting
        prefix has nothing left to say: the generation is over."""
        return (not self._stop_ids
                and not any(raw)
                and self._accepting_for(prefix_text))

    def _consume(self, token_id: int) -> bool:
        """Consume one allowed token; returns True when it terminated."""
        if token_id in self._stop_ids:
            self._terminated = True
            self._stop_token = token_id
            self._invalidate()
            return True
        text = self._text_of.get(token_id)
        if text is None:
            raise TokenRejectedError(
                f"token {token_id} has no text in the vocabulary")
        new_mask = _advance_wire(self._handle, text, self._context)
        self._tokens.append(token_id)
        self._prefix += text
        self._prefix_bytes = self._prefix.encode("utf-8")
        self._mask = new_mask
        self._invalidate()
        if self._drains_at_accepting(new_mask, self._prefix):
            self._terminated = True
            self._invalidate()
        return self._terminated

    def _validate(self, tokens):
        """(accepted prefix, terminated-at-stop) without changing the state."""
        self._check_open()
        token_list: list[int] = []
        for token in tokens:
            if isinstance(token, bool) or not isinstance(token, int):
                raise TypeError("token ids must be ints")
            token_list.append(token)
        if not token_list or self._terminated:
            return [], False
        accepted: list[int] = []
        wire = self.mask_wire()
        prefix = self._prefix
        probed = False
        terminated = False
        try:
            for token_id in token_list:
                if not _bit_allowed(wire, token_id, self._vocab_size):
                    break
                if token_id in self._stop_ids:
                    accepted.append(token_id)
                    terminated = True
                    break
                text = self._text_of.get(token_id)
                if text is None:
                    break
                raw = _advance_wire(self._handle, text, self._context)
                probed = True
                prefix += text
                if self._drains_at_accepting(raw, prefix):
                    accepted.append(token_id)
                    terminated = True
                    break
                wire = self._compute_effective(raw, prefix)
                accepted.append(token_id)
        finally:
            if probed:
                _step_wire(self._handle, self._prefix_bytes, self._context)
        return accepted, terminated
