"""Token-bitmask row helpers shared by the three structured-output adapters.

The engine emits the llguidance wire: packed little-endian u32 words, bit
i of word i/32 = token i allowed (``parsanol_mask_open`` / ``mask_step`` /
``mask_advance_into``, rs#530 / rs#1168). A batch bitmask is one row per
request; a row is ``(vocab_size + 31) // 32`` u32 words.

Three row containers are supported so the adapters run with or without
torch:

- :class:`Bitmask` -- the pure-Python stand-in: one ``bytearray`` per row
  holding the row's wire bytes. No numpy, no torch; the fill is a byte
  slice copy;
- a ``list`` of ``list[int]`` rows (each row the row's u32 words) or of
  ``bytearray`` rows -- convenient for callers that already hold words;
- a ``torch.Tensor`` (``int32``, shape ``(batch, words)``) -- llguidance's
  and vLLM's own bitmask type, when torch is installed.
"""

from __future__ import annotations

import sys

# Neutral sentinel for "torch not looked up yet" (None once looked up and
# absent). The import only happens when a non-Bitmask, non-list target is
# handed to the fill path, so the pure path never pays for torch.
_TORCH_UNCHECKED = object()
_TORCH = _TORCH_UNCHECKED


def torch_module():
    """The ``torch`` module when it is importable, else None (looked up once)."""
    global _TORCH
    if _TORCH is _TORCH_UNCHECKED:
        try:
            import torch
        except Exception:
            _TORCH = None
        else:
            _TORCH = torch
    return _TORCH


def words_from_wire(wire: bytes) -> list[int]:
    """The packed little-endian u32 words of an llguidance-wire mask."""
    if len(wire) % 4:
        raise ValueError("a mask wire must be a multiple of 4 bytes")
    if sys.byteorder == "little":
        return memoryview(wire).cast("I").tolist()
    return [int.from_bytes(wire[i:i + 4], "little")
            for i in range(0, len(wire), 4)]


def wire_from_words(words) -> bytes:
    """The little-endian wire bytes of a sequence of u32 words."""
    words = list(words)
    if sys.byteorder == "little":
        try:
            import array

            buf = array.array("I", (int(w) & 0xFFFFFFFF for w in words))
            return buf.tobytes()
        except Exception:  # pragma: no cover - non-32-bit unsigned int
            pass
    out = bytearray(len(words) * 4)
    for index, word in enumerate(words):
        out[index * 4:index * 4 + 4] = (int(word) & 0xFFFFFFFF).to_bytes(4, "little")
    return bytes(out)


def _bit_allowed(wire: bytes, token_id: int, vocab_size: int) -> bool:
    """Whether token ``token_id`` passes a wire mask over ``vocab_size``."""
    if token_id < 0 or token_id >= vocab_size:
        return False
    return bool(wire[token_id // 8] & (1 << (token_id % 8)))


def _set_bit(buf: bytearray, token_id: int, vocab_size: int, allowed: bool) -> None:
    """Set or clear token ``token_id``'s bit in a wire-byte row."""
    if token_id < 0 or token_id >= vocab_size:
        return
    byte_index = token_id // 8
    mask = 1 << (token_id % 8)
    if allowed:
        buf[byte_index] |= mask
    else:
        buf[byte_index] &= (~mask) & 0xFF


class Bitmask:
    """A pure-Python batch bitmask: per-request rows of the llguidance wire.

    ``Bitmask(rows, vocab_size)`` allocates ``rows`` rows of
    ``(vocab_size + 31) // 32`` u32 words. ``fill=-1`` (the default, matching
    llguidance's ``allocate_token_bitmask``) starts every row all-allowed;
    a grammar's ``fill_bitmask`` overwrites the whole row.
    """

    __slots__ = ("rows", "vocab_size", "word_count", "row_bytes", "_rows")

    def __init__(self, rows: int, vocab_size: int, *, fill: int = -1):
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
            raise ValueError("rows must be a non-negative int")
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0:
            raise ValueError("vocab_size must be a positive int")
        self.rows = rows
        self.vocab_size = vocab_size
        self.word_count = (vocab_size + 31) // 32
        self.row_bytes = self.word_count * 4
        pattern = wire_from_words([fill] * self.word_count)
        self._rows = [bytearray(pattern) for _ in range(rows)]

    @classmethod
    def allocate(cls, rows: int, vocab_size: int, *, fill: int = -1) -> "Bitmask":
        return cls(rows, vocab_size, fill=fill)

    def _row(self, index: int) -> bytearray:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("row index must be an int")
        return self._rows[index]

    def set_row(self, index: int, wire: bytes) -> None:
        """Write one row's wire bytes (zero-padded / truncated to the row)."""
        row = self._row(index)
        width = self.row_bytes
        if len(wire) > width:
            raise ValueError(
                f"mask wire is {len(wire)} bytes but the row is {width} bytes")
        row[:len(wire)] = wire
        if len(wire) < width:
            row[len(wire):] = bytes(width - len(wire))

    def row_bytes_at(self, index: int) -> bytes:
        """The row's wire bytes (a copy)."""
        return bytes(self._row(index))

    def words(self, index: int) -> list[int]:
        """The row's u32 words as ints."""
        return words_from_wire(bytes(self._row(index)))

    def is_allowed(self, index: int, token_id: int) -> bool:
        """Whether ``token_id`` is allowed in row ``index``."""
        if token_id < 0 or token_id >= self.vocab_size:
            return False
        return bool(self._row(index)[token_id // 8] & (1 << (token_id % 8)))

    def reset(self, *, fill: int = -1) -> None:
        """Restore every row to the unconstrained value (all bits set for -1)."""
        pattern = wire_from_words([fill] * self.word_count)
        for row in self._rows:
            row[:] = pattern

    def __len__(self) -> int:
        return self.rows

    def __repr__(self) -> str:
        return f"Bitmask(rows={self.rows}, vocab_size={self.vocab_size})"


def _torch_fill_row(tensor, index: int, wire: bytes) -> None:
    """Fill one row of a 2-D int32 torch bitmask from the wire bytes."""
    torch = torch_module()
    if tensor.dim() != 2:
        raise TypeError("a torch bitmask must be 2-D (batch, words)")
    if tensor.dtype != torch.int32:
        raise TypeError(f"a torch bitmask must be int32, got {tensor.dtype}")
    words = len(wire) // 4
    target_words = int(tensor.shape[1])
    if target_words < words:
        raise ValueError(
            f"the bitmask row holds {target_words} words but the mask wire has {words}")
    padded = wire if target_words == words else wire + bytes((target_words - words) * 4)
    if sys.byteorder == "little":
        # `frombuffer` over a writable bytearray is a zero-copy int32 view;
        # copy_ handles the device move when the tensor lives off the CPU.
        source = torch.frombuffer(bytearray(padded), dtype=torch.int32)
    else:  # pragma: no cover - big-endian hosts (s390x)
        source = torch.tensor(words_from_wire(padded), dtype=torch.int32)
    tensor[index].copy_(source)


def fill_row(bitmask, index: int, wire: bytes) -> None:
    """Write one grammar mask (llguidance wire bytes) into row ``index``.

    The row target may be a :class:`Bitmask`, a ``list`` of ``list[int]``
    or ``bytearray`` rows, or a 2-D ``int32`` ``torch.Tensor``. A row wider
    than the wire is zero-padded (tokens past the wire are disallowed); a
    row narrower than the wire is refused.
    """
    if isinstance(bitmask, Bitmask):
        bitmask.set_row(index, wire)
        return
    if isinstance(bitmask, (list, tuple)):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("row index must be an int")
        row = bitmask[index]
        if isinstance(row, (bytearray, memoryview)):
            if len(wire) > len(row):
                raise ValueError(
                    f"mask wire is {len(wire)} bytes but the row is {len(row)} bytes")
            row[:len(wire)] = wire
            if len(wire) < len(row):
                row[len(wire):] = bytes(len(row) - len(wire))
            return
        if isinstance(row, list):
            words = words_from_wire(wire)
            if len(row) < len(words):
                raise ValueError(
                    f"the bitmask row holds {len(row)} words but the mask wire has {len(words)}")
            if len(row) > len(words):
                words.extend([0] * (len(row) - len(words)))
            row[:] = words
            return
        raise TypeError(
            "a list bitmask's rows must be lists of u32 words or bytearrays, "
            f"got {type(row).__name__}")
    torch = torch_module()
    if torch is not None and isinstance(bitmask, torch.Tensor):
        _torch_fill_row(bitmask, index, wire)
        return
    raise TypeError(
        "bitmask must be a Bitmask, a list of rows, or a torch.Tensor, "
        f"got {type(bitmask).__name__}")
