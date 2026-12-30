"""Edit-aware bytecode-VM parse sessions (parsanol-py#183, engine rs#1155).

A :class:`VmSession` keeps the compiled program's rule-call memo and its
parse arena alive between calls: an edit re-parses only the changed region
and returns the shaped tree a fresh parse of the edited text produces
(the same Python objects :meth:`PargArtifact.parse` / ``parse_shaped``
return for that text).

The session door is the compiled binding's ``parsanol._native.VmSession``
(PyO3): a pure-Python install without the extension raises
:class:`ParsanolError` on construction. The engine derivation runs
released from the interpreter, so separate sessions (one per thread) run
in parallel under free-threaded CPython; concurrent calls on one session
serialize on its lock.

The shaped-tree pass is incremental too: the engine's own
``VmSession::normalize`` (rs#1169) runs the Parslet transform over the
session arena through its ``NormalizeCache``, keyed by raw arena container
identity, so an edit re-normalizes only the containers whose identity
changed and the shape cost follows the changed region rather than the
document size. (``stats()["normalize_hits"]`` / ``["normalize_misses"]``
report the engine's ``normalize_stats()`` counters of the last call; with
rs#1188 canonical key interning and last-wins sibling merging keep the
normalized tree equal to the fresh parse path.)

Programs outside the engine's reusable class (lookbehind, word
boundaries, LR-table runs, host callbacks) still open a session: the
engine cold-parses each edit for those (``stats()["cold"]`` after the
edit reports it).
"""

from __future__ import annotations

from . import _ffi
from ._ffi import ParsanolError


class VmSession:
    """An incremental parse session over one grammar entry.

    ``source`` is a portable grammar JSON string (the wire ``parse_shaped``
    takes), an artifact envelope JSON string (``entry`` selects its entry;
    None = the default entry), or a :class:`PargArtifact` (its ``entry``
    grammar is used). The grammar is compiled to the bytecode VM once,
    here; a grammar that does not compile raises :class:`ParsanolError`.
    """

    def __init__(self, source, entry: str | None = None) -> None:
        native = _ffi._native
        if native is None or not hasattr(native, "VmSession"):
            raise ParsanolError(
                "the compiled binding (parsanol._native with VmSession) is not "
                "available in this install"
            )
        if isinstance(source, str):
            grammar_json = source
        else:
            try:
                grammar_json = source._grammar_json(entry)
            except AttributeError:
                raise TypeError(
                    "source must be a grammar/artifact JSON str or a PargArtifact"
                ) from None
            entry = None  # the grammar wire is already the selected entry
        self._session = native.VmSession(grammar_json, entry)

    def parse(self, input_text: str):
        """Parse ``input_text`` from scratch, keeping the memo and arena for
        later edits. Returns the shaped tree; raises :class:`ParsanolError`
        on a rejected input (the session drops its tree and the next call
        cold-parses)."""
        return self._session.parse(input_text)

    def parse_with_edit(
        self, input_text: str, offset: int, old_length: int, new_length: int
    ):
        """Re-parse after one edit: ``input_text`` is the document after
        replacing the byte span ``[offset, offset + old_length)`` with
        ``new_length`` bytes. Returns the shaped tree a fresh parse of
        ``input_text`` produces; raises :class:`ParsanolError` on a
        rejected input. An edit that does not fit the session's state (or a
        program outside the reusable class) falls back to a cold parse —
        ``stats()["cold"]`` reports it."""
        return self._session.parse_with_edit(
            input_text, offset, old_length, new_length
        )

    def edit(
        self, input_text: str, offset: int, old_length: int, new_length: int
    ):
        """Alias of :meth:`parse_with_edit`."""
        return self._session.parse_with_edit(
            input_text, offset, old_length, new_length
        )

    def stats(self) -> dict:
        """The session's counters for the most recent parse: the engine's
        memo and reuse counters (``hits``, ``misses``, ``stores``,
        ``entries``, ``kept_prefix``, ``shifted_suffix``, ``dropped``,
        ``cold``, ``compacted``, ``compactions``), ``memo_len``,
        ``input_len``, ``has_tree``, the phase timings in microseconds
        (``last_derive_us`` engine derivation, ``last_shape_us`` the
        engine's incremental normalize, ``last_build_us`` Python object
        build) and the normalize cache counters ``normalize_hits`` /
        ``normalize_misses`` (the engine's ``normalize_stats()``)."""
        return self._session.stats()

    def close(self) -> None:
        """Release the engine session (its memo and arena). Idempotent;
        further calls raise :class:`ParsanolError`."""
        self._session.close()

    @property
    def closed(self) -> bool:
        """Whether the session was closed."""
        return self._session.closed

    @property
    def has_tree(self) -> bool:
        """Whether the session holds a tree (False after a failed parse)."""
        return self._session.has_tree()

    @property
    def input_len(self) -> int:
        """Length of the input the session's tree currently reflects."""
        return self._session.input_len()

    @property
    def memo_len(self) -> int:
        """Number of memo entries the session currently carries."""
        return self._session.memo_len()

    @property
    def compactions(self) -> int:
        """Number of arena compactions performed so far."""
        return self._session.compactions()

    def __enter__(self) -> "VmSession":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
