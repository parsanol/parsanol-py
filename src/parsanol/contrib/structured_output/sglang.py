"""SGLang grammar-backend shape over the parsanol mask ABI.

Mirrors SGLang v1.0.1 ``python/sglang/srt/constrained/base_grammar_backend.py``:
``BaseGrammarBackend`` (the cache + ``dispatch_json`` / ``dispatch_regex`` /
``dispatch_ebnf`` / ``dispatch_structural_tag`` / ``dispatch_fallback``
seams and ``_init_value_dispatch``), ``BaseGrammarObject`` (``accept_token``
/ ``try_accept_tokens`` / ``rollback`` / ``is_terminated`` /
``allocate_vocab_mask`` / ``fill_vocab_mask`` / ``fill_vocab_mask_batched``
/ ``reset_vocab_mask`` / ``move_vocab_mask`` / ``apply_vocab_mask`` /
``copy``) and ``InvalidGrammarObject``; the constructor mirrors SGLang's
``GuidanceBackend`` (``tokenizer, any_whitespace, whitespace_pattern,
n_vocab, eos_token_ids, cache_limit_bytes``) plus the parsanol-specific
``vocab`` (the decoded ``(id, text)`` vocabulary, required).

When SGLang is importable the base classes and ``InvalidGrammarObject`` are
SGLang's own; otherwise the same shapes are defined here, so this module
and its tests run without SGLang or torch. Bitmasks may be 2-D int32
``torch.Tensor`` (SGLang's own type) or the pure :class:`Bitmask` /
list-of-rows forms.

Dispatch behaviour: ``dispatch_regex`` and ``dispatch_ebnf`` lower through
``_grammar`` (a PARG artifact, regex, or EBNF/Lark); ``dispatch_json``
routes through ``schema_lowering`` (the engine's JSON Schema -> PARG
lowering, parsanol-rs#1227) and otherwise returns an
``InvalidGrammarObject`` naming the issue; ``dispatch_structural_tag`` is
refused the same way. A lowering or compile error returns an
``InvalidGrammarObject`` carrying the message, mirroring SGLang's
``GuidanceBackend``.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from ._bitmask import Bitmask, torch_module
from ._grammar import lower_grammar, lower_json_schema, lower_regex
from ._session import ParsanolMaskSession, normalize_vocab

try:  # pragma: no cover - exercised only where SGLang is installed
    from sglang.srt.constrained.base_grammar_backend import (
        BaseGrammarBackend as _BaseGrammarBackend,
        BaseGrammarObject as _BaseGrammarObject,
        GrammarRow,
        GrammarStats,
        InvalidGrammarObject,
    )

    SGLANG_AVAILABLE = True
except Exception:  # pragma: no cover - the pure-Python protocol shape
    SGLANG_AVAILABLE = False

    @dataclass
    class GrammarStats:  # type: ignore[no-redef]
        """SGLang v1.0.1 ``GrammarStats``."""

        compilation_time: Optional[float] = None
        schema_count: Optional[int] = None
        ebnf_size: Optional[int] = None
        is_cache_hit: bool = False
        is_grammar_aborted: bool = False
        tree_traversal_time: List[float] = field(default_factory=list)
        dispatch_type: Optional[str] = None
        num_timeout: int = 0

    class GrammarRow(NamedTuple):  # type: ignore[no-redef]
        """Grammar and destination row for a batched vocab-mask fill."""

        row: int
        grammar: "BaseGrammarObject"

    class BaseGrammarObject:  # type: ignore[no-redef]
        """SGLang v1.0.1 ``BaseGrammarObject``."""

        def __init__(self):
            self._finished = False
            self.grammar_stats = None
            self.current_token = None

        def __repr__(self):
            return f"{type(self).__name__}()"

        def maybe_init_reasoning(self, reasoning: bool):
            pass

        def accept_token(self, token: int) -> None:
            raise NotImplementedError()

        def rollback(self, k: int):
            raise NotImplementedError()

        def try_accept_tokens(self, tokens: List[int]) -> bool:
            return False

        def is_terminated(self):
            return False

        def allocate_vocab_mask(self, vocab_size: int, batch_size: int, device):
            raise NotImplementedError()

        def fill_vocab_mask(self, vocab_mask, idx: int) -> None:
            raise NotImplementedError()

        @staticmethod
        def fill_vocab_mask_batched(entries: List[GrammarRow], vocab_mask) -> None:
            for entry in entries:
                entry.grammar.fill_vocab_mask(vocab_mask, entry.row)

        @staticmethod
        def reset_vocab_mask(vocab_mask) -> None:
            raise NotImplementedError()

        @staticmethod
        def move_vocab_mask(vocab_mask, device):
            raise NotImplementedError()

        @staticmethod
        def apply_vocab_mask(logits, vocab_mask) -> None:
            raise NotImplementedError()

        def copy(self) -> "BaseGrammarObject":
            return self

        copy_is_independent = False

        def restore_after_rollback(self, snapshot: "BaseGrammarObject") -> "BaseGrammarObject":
            self.current_token = None
            self.finished = False
            return self

        def memory_size_bytes(self) -> Optional[int]:
            return None

        @property
        def finished(self):
            return self._finished

        @finished.setter
        def finished(self, finished):
            self._finished = finished

    class InvalidGrammarObject(BaseGrammarObject):  # type: ignore[no-redef]
        """SGLang v1.0.1 ``InvalidGrammarObject``: a failed compile result."""

        def __init__(self, error_message: str = "Unknown grammar error"):
            super().__init__()
            self.error_message = error_message

        def __repr__(self):
            return f"InvalidGrammarObject(error_message={self.error_message!r})"

        def memory_size_bytes(self) -> int:
            return len(self.error_message.encode("utf-8", "replace"))

    class BaseGrammarBackend:  # type: ignore[no-redef]
        """SGLang v1.0.1 ``BaseGrammarBackend`` (byte-budgeted LRU cache)."""

        _enable_strict_thinking: bool = False
        DEFAULT_CACHE_LIMIT_BYTES = 1 << 30
        NOMINAL_GRAMMAR_BYTES = 1 << 20

        def __init__(self, cache_limit_bytes: Optional[int] = None):
            self.executor = ThreadPoolExecutor()
            if cache_limit_bytes is None:
                cache_limit_bytes = self.DEFAULT_CACHE_LIMIT_BYTES
            self.cache_limit_bytes = int(cache_limit_bytes)
            self.cache: OrderedDict[Tuple[str, str], BaseGrammarObject] = OrderedDict()
            self._cache_entry_bytes: Dict[Tuple[str, str], int] = {}
            self.cache_size_bytes = 0

        def _not_supported(self, key_type: str, key_string: str) -> BaseGrammarObject:
            return InvalidGrammarObject()

        @property
        def enable_strict_thinking(self):
            return self._enable_strict_thinking

        def get_request_grammar_key(self, key, *, input_ids: Sequence[int],
                                    thinking_budget: Optional[int],
                                    answer_frame: Optional[str] = None):
            return key

        def reserve_framing_tokens(self, token_ids: Sequence[int]) -> None:
            pass

        def compile_framed_grammar(self, grammar, frame) -> Optional[BaseGrammarObject]:
            return None

        @property
        def is_support_token_filter(self):
            return False

        def set_token_filter(self, vocab_mask, token_ids, batch_idx,
                             is_allowed=True, reset_vocab_mask=True):
            pass

        def init_strict_reasoning_grammar(self, reasoning: bool):
            return None

        def dispatch_fallback(self, key_type: str, key_string: str) -> BaseGrammarObject:
            raise ValueError(f"Invalid key_type: {key_type}={key_string}")

        def dispatch_json(self, key_string: str) -> BaseGrammarObject:
            return self._not_supported("json", key_string)

        def dispatch_regex(self, key_string: str) -> BaseGrammarObject:
            return self._not_supported("regex", key_string)

        def dispatch_ebnf(self, key_string: str) -> BaseGrammarObject:
            return self._not_supported("ebnf", key_string)

        def wrap_full_assistant_grammar(self, grammar: BaseGrammarObject,
                                        key_string: str) -> BaseGrammarObject:
            return grammar

        def dispatch_structural_tag(self, key_string: str) -> BaseGrammarObject:
            return self._not_supported("structural_tag", key_string)

        def _init_value_dispatch(self, key: Tuple[str, str],
                                 require_reasoning: bool) -> BaseGrammarObject:
            key_type, key_string = key
            if _grammar_key_contains_nul(key_type, key_string):
                return InvalidGrammarObject(
                    f"Invalid {key_type}: NUL bytes (\\u0000) are not allowed")
            if key_type == "json":
                grammar = self.dispatch_json(key_string)
            elif key_type == "regex":
                grammar = self.dispatch_regex(key_string)
            elif key_type in ("ebnf", "full_assistant_ebnf"):
                grammar = self.dispatch_ebnf(key_string)
                if (key_type == "full_assistant_ebnf" and grammar is not None
                        and not isinstance(grammar, InvalidGrammarObject)):
                    grammar = self.wrap_full_assistant_grammar(grammar, key_string)
            elif key_type == "structural_tag":
                grammar = self.dispatch_structural_tag(key_string)
            else:
                grammar = self.dispatch_fallback(key_type, key_string)
            return grammar

        def get_cached_or_future_value(self, key: Tuple[str, str], require_reasoning: bool):
            value = self.cache.get(key)
            if value:
                self.cache.move_to_end(key)
                copied_value = value.copy()
                copied_value.maybe_init_reasoning(require_reasoning)
                return copied_value, True
            value = self.executor.submit(self._init_value_dispatch, key, require_reasoning)
            return value, False

        @staticmethod
        def key_bytes(key: Tuple[str, str]) -> int:
            return sum(len(str(part).encode("utf-8", "replace")) for part in key)

        def _charge_bytes(self, key: Tuple[str, str], value: BaseGrammarObject) -> int:
            size = value.memory_size_bytes()
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                size = self.NOMINAL_GRAMMAR_BYTES
            return size + self.key_bytes(key)

        def _over_budget(self) -> bool:
            return 0 < self.cache_limit_bytes < self.cache_size_bytes

        def set_cache(self, key: Tuple[str, str], value: BaseGrammarObject):
            if key in self._cache_entry_bytes:
                self.cache_size_bytes -= self._cache_entry_bytes[key]
            self.cache[key] = value
            self.cache.move_to_end(key)
            size = self._charge_bytes(key, value)
            self._cache_entry_bytes[key] = size
            self.cache_size_bytes += size
            while len(self.cache) > 1 and self._over_budget():
                evicted_key, _ = self.cache.popitem(last=False)
                self.cache_size_bytes -= self._cache_entry_bytes.pop(evicted_key, 0)

        def discard_cache(self, key: Tuple[str, str]) -> None:
            if key in self.cache:
                del self.cache[key]
                self.cache_size_bytes -= self._cache_entry_bytes.pop(key, 0)

        def reset(self):
            self.cache.clear()
            self._cache_entry_bytes.clear()
            self.cache_size_bytes = 0

    def _grammar_key_contains_nul(key_type: str, key_string: str) -> bool:
        if "\x00" in key_string:
            return True
        if key_type not in ("json", "structural_tag"):
            return False
        import json

        try:
            decoded = json.loads(key_string)
        except ValueError:
            return False
        stack = [decoded]
        while stack:
            node = stack.pop()
            if isinstance(node, str):
                if "\x00" in node:
                    return True
            elif isinstance(node, dict):
                stack.extend(node.keys())
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
        return False

    _BaseGrammarBackend = BaseGrammarBackend
    _BaseGrammarObject = BaseGrammarObject


def _normalize_eos_token_ids(eos_token_ids) -> tuple[int, ...]:
    if eos_token_ids is None:
        return ()
    if isinstance(eos_token_ids, int) and not isinstance(eos_token_ids, bool):
        return (eos_token_ids,)
    return tuple(int(token_id) for token_id in eos_token_ids)


def _torch_apply_vocab_mask(logits, vocab_mask, torch) -> None:
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    if vocab_mask.dim() == 1:
        vocab_mask = vocab_mask.unsqueeze(0)
    if vocab_mask.dtype != torch.int32:
        raise TypeError("Mask must be int32")
    if logits.dim() != 2:
        raise ValueError("Logits must be 2D")
    batch, vocab = logits.shape
    mask_batch, mask_words = vocab_mask.shape
    if batch != mask_batch:
        raise ValueError("Batch size mismatch")
    cutoff = 32 * mask_words
    if vocab > cutoff:
        logits[:, cutoff:] = float("-inf")
        logits = logits[:, :cutoff]
    mask = vocab_mask.to(logits.device)
    mask_expanded = torch.repeat_interleave(mask, 32, dim=1)
    bit_indices = torch.arange(32, device=logits.device, dtype=torch.int32).repeat(mask_words)
    bit_masks = (mask_expanded >> bit_indices) & 1
    bit_masks = bit_masks[:, :logits.shape[1]]
    logits.masked_fill_(bit_masks == 0, float("-inf"))


def _apply_vocab_mask_pure(logits, vocab_mask) -> None:
    if not isinstance(logits, (list, tuple)) or not logits:
        raise TypeError("pure-Python logits must be a non-empty list of rows")
    single_row = not isinstance(logits[0], (list, tuple))
    rows = [logits] if single_row else logits
    if isinstance(vocab_mask, Bitmask):
        if len(vocab_mask) != len(rows):
            raise ValueError("Batch size mismatch")
        for row_index, row in enumerate(rows):
            for token_id in range(len(row)):
                if not vocab_mask.is_allowed(row_index, token_id):
                    row[token_id] = float("-inf")
        return
    if isinstance(vocab_mask, (list, tuple)):
        if len(vocab_mask) != len(rows):
            raise ValueError("Batch size mismatch")
        for row_index, row in enumerate(rows):
            mask_row = vocab_mask[row_index]
            if isinstance(mask_row, (bytearray, memoryview)):
                mask_bits = len(mask_row) * 8
                for token_id in range(len(row)):
                    if token_id >= mask_bits or not (
                            mask_row[token_id // 8] & (1 << (token_id % 8))):
                        row[token_id] = float("-inf")
            elif isinstance(mask_row, list):
                mask_bits = len(mask_row) * 32
                for token_id in range(len(row)):
                    if token_id >= mask_bits or not (
                            (mask_row[token_id // 32] >> (token_id % 32)) & 1):
                        row[token_id] = float("-inf")
            else:
                raise TypeError(
                    "list bitmask rows must be lists of u32 words or bytearrays, "
                    f"got {type(mask_row).__name__}")
        return
    raise TypeError(
        "vocab_mask must be a Bitmask, a list of rows, or a torch.Tensor, "
        f"got {type(vocab_mask).__name__}")


class ParsanolGrammarObject(_BaseGrammarObject):
    """The SGLang ``BaseGrammarObject`` over one parsanol mask session.

    ``copy()`` returns an independent object (its own engine mask handle):
    SGLang caches a template grammar and hands each request its copy.
    """

    copy_is_independent = True

    def __init__(self, session: ParsanolMaskSession):
        super().__init__()
        self._session = session

    @property
    def finished(self):
        return self._session.is_terminated()

    @finished.setter
    def finished(self, value):
        # Termination is the session's state; the base-class setter is a
        # compatibility hook only.
        self._finished = value

    def accept_token(self, token: int) -> None:
        self._session.accept_token(int(token))

    def try_accept_tokens(self, tokens: List[int]) -> bool:
        if self._session.is_terminated():
            return False
        accepted = self._session.validate_tokens(tokens)
        if len(accepted) != len(tokens):
            return False
        for token in tokens:
            self._session.accept_token(int(token))
        return True

    def rollback(self, k: int) -> None:
        self._session.rollback(k)

    def is_terminated(self) -> bool:
        return self._session.is_terminated()

    def allocate_vocab_mask(self, vocab_size: int, batch_size: int, device):
        if int(vocab_size) != self._session.vocab_size:
            raise ValueError(
                f"vocab_size {vocab_size} does not match the grammar's vocabulary "
                f"size {self._session.vocab_size}")
        torch = torch_module()
        if torch is not None:
            shape = (batch_size, self._session.word_count)
            try:
                return torch.full(shape, -1, dtype=torch.int32,
                                  pin_memory=torch.cuda.is_available())
            except RuntimeError:
                return torch.full(shape, -1, dtype=torch.int32)
        return Bitmask.allocate(batch_size, vocab_size)

    def fill_vocab_mask(self, vocab_mask, idx: int) -> None:
        self._session.fill_bitmask(vocab_mask, idx)

    @staticmethod
    def reset_vocab_mask(vocab_mask) -> None:
        if isinstance(vocab_mask, Bitmask):
            vocab_mask.reset(fill=-1)
            return
        if isinstance(vocab_mask, list):
            for row in vocab_mask:
                if isinstance(row, list):
                    row[:] = [-1] * len(row)
                elif isinstance(row, (bytearray, memoryview)):
                    row[:] = b"\xff" * len(row)
                else:
                    raise TypeError(
                        "list bitmask rows must be lists of u32 words or bytearrays, "
                        f"got {type(row).__name__}")
            return
        torch = torch_module()
        if torch is not None and isinstance(vocab_mask, torch.Tensor):
            if vocab_mask.dtype != torch.int32:
                raise TypeError(
                    f"llguidance requires a packed int32 mask, got {vocab_mask.dtype}")
            vocab_mask.fill_(-1)
            return
        raise TypeError(
            "vocab_mask must be a Bitmask, a list of rows, or a torch.Tensor, "
            f"got {type(vocab_mask).__name__}")

    @staticmethod
    def move_vocab_mask(vocab_mask, device):
        torch = torch_module()
        if torch is not None and isinstance(vocab_mask, torch.Tensor):
            return vocab_mask.to(device, non_blocking=True)
        return vocab_mask

    @staticmethod
    def apply_vocab_mask(logits, vocab_mask) -> None:
        torch = torch_module()
        if torch is not None and isinstance(logits, torch.Tensor):
            if not isinstance(vocab_mask, torch.Tensor):
                raise TypeError(
                    "torch logits need a torch.Tensor vocab_mask, "
                    f"got {type(vocab_mask).__name__}")
            _torch_apply_vocab_mask(logits, vocab_mask, torch)
            return
        if torch is not None and isinstance(vocab_mask, torch.Tensor):
            raise TypeError("a torch.Tensor vocab_mask needs torch tensor logits")
        _apply_vocab_mask_pure(logits, vocab_mask)

    def copy(self) -> "ParsanolGrammarObject":
        return ParsanolGrammarObject(self._session.clone())

    def memory_size_bytes(self) -> Optional[int]:
        return None

    @property
    def prefix(self) -> str:
        """The decoded prefix text of the accepted tokens (parsanol)."""
        return self._session.prefix

    @property
    def vocab_size(self) -> int:
        return self._session.vocab_size

    def mask_wire(self) -> bytes:
        """The effective next-step mask in the llguidance wire format."""
        return self._session.mask_wire()

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "ParsanolGrammarObject":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (f"ParsanolGrammarObject(prefix={self._session.prefix!r}, "
                f"terminated={self._session.is_terminated()})")


class ParsanolGrammarBackend(_BaseGrammarBackend):
    """The SGLang ``BaseGrammarBackend`` over parsanol mask sessions.

    Mirrors SGLang's ``GuidanceBackend`` constructor and adds the
    parsanol-side vocabulary: pass ``vocab=[(token id, decoded text), ...]``
    (or as the ``tokenizer`` argument when it is such a list). ``n_vocab`` /
    ``vocab_size`` declare the model's vocabulary size, ``eos_token_ids``
    the request stop ids, ``entry`` the artifact entry,
    ``cache_limit_bytes`` the cache budget (see ``BaseGrammarBackend``),
    ``schema_lowering`` the JSON Schema lowering hook (parsanol-rs#1227).
    """

    def __init__(self, tokenizer=None, any_whitespace: bool = True,
                 whitespace_pattern=None, n_vocab=None, eos_token_ids=None, *,
                 vocab=None, vocab_size=None, entry: str | None = None,
                 cache_limit_bytes: Optional[int] = None, native_context=None,
                 schema_lowering=None):
        super().__init__(cache_limit_bytes=cache_limit_bytes)
        self.tokenizer = tokenizer
        self.any_whitespace = any_whitespace
        self.whitespace_pattern = whitespace_pattern
        if vocab is None:
            if isinstance(tokenizer, (list, tuple)):
                vocab = tokenizer
            elif tokenizer is not None and getattr(tokenizer, "vocab", None) is not None:
                vocab = tokenizer.vocab
            else:
                raise ValueError(
                    "parsanol's SGLang grammar backend needs the decoded token "
                    "vocabulary: pass vocab=[(token id, text), ...] (an SGLang "
                    "tokenizer alone does not expose decoded token texts)")
        if vocab_size is None:
            vocab_size = n_vocab
        pairs, resolved_size, _text_of, stop_ids = normalize_vocab(
            vocab, vocab_size, _normalize_eos_token_ids(eos_token_ids))
        self._vocab_pairs = pairs
        self._vocab_size = resolved_size
        self._stop_ids = stop_ids
        self.entry = entry
        self.native_context = native_context
        self.schema_lowering = schema_lowering

    def _make_session(self, artifact_text: str) -> ParsanolMaskSession:
        return ParsanolMaskSession(
            artifact_text, self.entry, vocab=self._vocab_pairs,
            vocab_size=self._vocab_size, stop_token_ids=self._stop_ids,
            native_context=self.native_context)

    def _from_serialized(self, artifact_text: str) -> _BaseGrammarObject:
        try:
            return ParsanolGrammarObject(self._make_session(artifact_text))
        except Exception as error:
            return InvalidGrammarObject(str(error))

    def dispatch_json(self, key_string: str) -> _BaseGrammarObject:
        try:
            return self._from_serialized(
                lower_json_schema(key_string, schema_lowering=self.schema_lowering))
        except Exception as error:
            return InvalidGrammarObject(str(error))

    def dispatch_regex(self, key_string: str) -> _BaseGrammarObject:
        try:
            return self._from_serialized(lower_regex(key_string))
        except Exception as error:
            return InvalidGrammarObject(str(error))

    def dispatch_ebnf(self, key_string: str) -> _BaseGrammarObject:
        try:
            return self._from_serialized(lower_grammar(key_string))
        except Exception as error:
            return InvalidGrammarObject(str(error))

    def dispatch_structural_tag(self, key_string: str) -> _BaseGrammarObject:
        return InvalidGrammarObject(
            "parsanol: structural tags need a JSON Schema -> PARG lowering "
            "(parsanol-rs#1227), which this engine build does not ship")

    def __repr__(self) -> str:
        return (f"ParsanolGrammarBackend(vocab_size={self._vocab_size}, "
                f"entry={self.entry!r})")


__all__ = [
    "SGLANG_AVAILABLE",
    "GrammarRow",
    "GrammarStats",
    "ParsanolGrammarBackend",
    "ParsanolGrammarObject",
    "InvalidGrammarObject",
]
