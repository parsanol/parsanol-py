"""The edit-aware bytecode-VM parse session (parsanol-py#183, engine rs#1155).

`parsanol.VmSession` (the compiled binding's `parsanol._native.VmSession`)
carries the VM's rule-call memo and arena across edits: an edit re-parses
only the changed region and returns the shaped tree a fresh parse produces.
These tests pin the wire identity against the fresh parse path
(`PargArtifact.parse` / `parse_shaped`) across fixtures and an edit
sequence, the reuse counters, error recovery and the session lifecycle.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from parsanol import PargArtifact, ParsanolError, VmSession, _ffi

FIXTURES = Path(__file__).resolve().parent / "fixtures"
JSON_FIXTURE = FIXTURES / "constrain_json.json"
ENTRY = "main"
DOC = ('{"key": 1, "value": [10, 20, 30], "alpha": {"id": 7, '
       '"deep": [true, null]}, "beta": "text"}')


def require_session() -> None:
    if _ffi._native is None or not hasattr(_ffi._native, "VmSession"):
        pytest.skip("the compiled binding lacks VmSession")
    try:
        version = _ffi.engine_version()
    except Exception:  # noqa: BLE001 - no engine in this environment
        pytest.skip("no native engine in this environment")
    if not _ffi._native_eligible(None, version):
        pytest.skip("the compiled binding does not match the loaded engine")


def json_artifact() -> PargArtifact:
    return PargArtifact(JSON_FIXTURE.read_text(encoding="utf-8"))


def apply_edit(text: str, find: str, replacement: str):
    """Replace the first occurrence of `find`: (edited, offset, old_len, new_len)."""
    offset = text.index(find)
    edited = text[:offset] + replacement + text[offset + len(find):]
    return edited, offset, len(find.encode("utf-8")), len(replacement.encode("utf-8"))


# -- parity with the fresh parse -------------------------------------------


def test_the_session_parses_fixture_cases_like_a_fresh_parse() -> None:
    """Every accepted fixture case the bytecode VM compiles shapes to the
    same Python objects a fresh `PargArtifact.parse` returns."""
    require_session()
    checked = 0
    for fixture in sorted(FIXTURES.glob("*.json")):
        try:
            artifact = PargArtifact(fixture.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - not a loadable artifact fixture
            continue
        for entry in artifact.entry_names():
            try:
                session = VmSession(artifact, entry)
            except ParsanolError:
                continue  # a grammar outside the bytecode VM class
            for case in artifact.envelope.get("tests") or []:
                if case.get("kind") != "accept":
                    continue
                if (case.get("entry") or entry) != entry:
                    continue
                text = case["input"]
                assert session.parse(text) == artifact.parse(text, entry), (
                    fixture.name, entry, text)
                checked += 1
    assert checked >= 20, f"expected fixture accept cases, checked {checked}"


def test_edits_reuse_the_memo_and_match_a_fresh_parse() -> None:
    """An edit sequence (replace, insert, delete) reuses the carried memo
    (`cold` false, reuse counters non-zero) and every tree equals a fresh
    parse of the edited text."""
    require_session()
    artifact = json_artifact()
    session = VmSession(artifact, ENTRY)
    current = DOC
    tree = session.parse(current)
    assert tree == artifact.parse(current, ENTRY)
    assert session.stats()["cold"] is True
    assert session.has_tree is True
    assert session.input_len == len(current.encode("utf-8"))

    edits = [
        ("20", "2000"),
        ('"beta": "text"', '"gamma": [1, 2], "beta": "text"'),
        ('"text"', '"a much longer string value"'),
        ("true", "false"),
        ('"gamma": [1, 2], ', ""),
        ('"key": 1', '"key": 42'),
    ]
    for find, replacement in edits:
        current, offset, old_length, new_length = apply_edit(current, find, replacement)
        tree = session.parse_with_edit(current, offset, old_length, new_length)
        assert tree == artifact.parse(current, ENTRY), (find, replacement)
        stats = session.stats()
        assert stats["cold"] is False, (find, replacement)
        assert stats["hits"] > 0 and stats["stores"] > 0, stats
        assert stats["kept_prefix"] + stats["shifted_suffix"] > 0, stats
        assert stats["memo_len"] == stats["entries"] > 0, stats
        assert stats["normalize_hits"] > 0 and stats["normalize_misses"] > 0, stats
        assert stats["has_tree"] is True and stats["input_len"] == len(current.encode("utf-8"))
        assert session.input_len == len(current.encode("utf-8"))
        assert session.memo_len == stats["entries"]
        assert session.compactions == stats["compactions"]
    session.close()


def test_multibyte_edits_shift_slice_offsets_like_a_fresh_parse() -> None:
    """Edits whose prefix contains multi-byte UTF-8 characters shift the
    cached normalized slices by their byte delta (the engine's
    `NormalizeCache` over the session arena); every tree
    (offset/length/line/column included) equals the fresh parse."""
    require_session()
    artifact = json_artifact()
    session = VmSession(artifact, ENTRY)
    current = '{"a": "héllo", "b": "wörld", "c": [1, 2]}'
    assert session.parse(current) == artifact.parse(current, ENTRY)
    edits = [
        ("wörld", "wörld wïde"),
        ('"héllo"', '"h"'),
        ('"c": [1, 2]', '"c": [], "d": "é"'),
        ("ï", "i"),
    ]
    for find, replacement in edits:
        offset = len(current[: current.index(find)].encode("utf-8"))
        edited = current[: current.index(find)] + replacement + current[current.index(find) + len(find):]
        tree = session.parse_with_edit(
            edited,
            offset,
            len(find.encode("utf-8")),
            len(replacement.encode("utf-8")),
        )
        assert tree == artifact.parse(edited, ENTRY), (find, replacement)
        stats = session.stats()
        assert stats["cold"] is False, (find, replacement)
        assert stats["normalize_hits"] > 0, (find, replacement)
        assert stats["input_len"] == len(edited.encode("utf-8")), stats
        current = edited
    session.close()


def test_the_edit_alias_matches_parse_with_edit() -> None:
    require_session()
    artifact = json_artifact()
    edited, offset, old_length, new_length = apply_edit(DOC, "20", "2000")
    one = VmSession(artifact, ENTRY)
    two = VmSession(artifact, ENTRY)
    one.parse(DOC)
    two.parse(DOC)
    assert one.edit(edited, offset, old_length, new_length) == artifact.parse(edited, ENTRY)
    assert two.parse_with_edit(edited, offset, old_length, new_length) == \
        artifact.parse(edited, ENTRY)


def test_duplicate_capture_labels_shape_like_a_fresh_parse() -> None:
    """`{"a": "b"}` parses both the object key and the string value under
    the JSON grammar's `string` capture: with rs#1188 both paths intern
    capture keys canonically and a sequence of sibling hashes merges
    last-wins, so the engine `VmSession::normalize` tree equals the fresh
    parse tree — before and after edits."""
    require_session()
    artifact = json_artifact()
    session = VmSession(artifact, ENTRY)
    single = '{"a": "b"}'
    tree = session.parse(single)
    assert tree == artifact.parse(single, ENTRY)
    assert tree["object"]["member"]["string"] == {
        "value": '"b"', "line": 1, "column": 7, "offset": 6, "length": 3,
    }
    current = '{"a": "b", "c": {"d": "e"}}'
    assert session.parse(current) == artifact.parse(current, ENTRY)
    for find, replacement in (
        ('"b"', '"bc"'),
        ('"a"', '"abc"'),
        ('"e"', '"efg"'),
    ):
        current, offset, old_length, new_length = apply_edit(current, find, replacement)
        assert session.parse_with_edit(current, offset, old_length, new_length) == \
            artifact.parse(current, ENTRY), find
        assert session.stats()["cold"] is False, find
    session.close()


def test_a_parse_error_is_recovered_by_the_next_call() -> None:
    require_session()
    artifact = json_artifact()
    session = VmSession(artifact, ENTRY)
    session.parse(DOC)
    with pytest.raises(ParsanolError):
        session.parse("{")
    assert session.has_tree is False
    assert session.stats()["has_tree"] is False
    # a fresh parse recovers (cold)
    tree = session.parse(DOC)
    assert tree == artifact.parse(DOC, ENTRY)
    assert session.has_tree is True
    assert session.stats()["cold"] is True
    # a rejected edit drops the tree; the next edit cold-parses and matches
    invalid, offset, old_length, new_length = apply_edit(DOC, '"key": 1', '"key" 1')
    with pytest.raises(ParsanolError):
        session.parse_with_edit(invalid, offset, old_length, new_length)
    assert session.has_tree is False
    tree = session.parse_with_edit(DOC, 0, 0, 0)
    assert tree == artifact.parse(DOC, ENTRY)
    assert session.stats()["cold"] is True
    session.close()


def test_an_edit_that_does_not_fit_falls_back_to_a_cold_parse() -> None:
    require_session()
    artifact = json_artifact()
    session = VmSession(artifact, ENTRY)
    session.parse(DOC)
    other = '{"x": [1, 2, true]}'
    # the span does not describe a transition from DOC to `other`:
    # the engine falls back to a cold parse of the given text
    tree = session.parse_with_edit(other, 0, 0, 0)
    assert tree == artifact.parse(other, ENTRY)
    assert session.stats()["cold"] is True
    assert session.input_len == len(other.encode("utf-8"))
    # a no-op edit of the current text still fits and reuses
    tree = session.parse_with_edit(other, 0, 0, 0)
    assert tree == artifact.parse(other, ENTRY)
    assert session.stats()["cold"] is False
    session.close()


# -- construction, lifecycle, errors ---------------------------------------


def test_grammar_forms_and_open_errors() -> None:
    require_session()
    artifact = json_artifact()
    envelope = JSON_FIXTURE.read_text(encoding="utf-8")
    expected = artifact.parse(DOC, ENTRY)
    # artifact envelope JSON string (+ entry), a PargArtifact, and a bare
    # portable grammar wire are all accepted
    assert VmSession(envelope, ENTRY).parse(DOC) == expected
    assert VmSession(artifact, ENTRY).parse(DOC) == expected
    grammar = '{"root": 0, "atoms": [{"Str": {"pattern": "ab"}}]}'
    session = VmSession(grammar)
    assert session.parse("ab") == _ffi.parse_shaped(grammar, "ab")
    with pytest.raises(ParsanolError):
        session.parse("zz")
    with pytest.raises(ParsanolError):
        VmSession(envelope, "no-such-entry")
    with pytest.raises(ParsanolError):
        VmSession("{not json")
    # a grammar the bytecode VM does not compile (a Constant atom)
    constant = ('{"root": 0, "atoms": '
                '[{"Constant": {"value": {"Bool": true}}}]}')
    with pytest.raises(ParsanolError):
        VmSession(constant)
    with pytest.raises(TypeError):
        VmSession(123)
    with pytest.raises(KeyError):
        VmSession(artifact, "no-such-entry")


def test_session_lifecycle_and_closed_errors() -> None:
    require_session()
    artifact = json_artifact()
    session = VmSession(artifact, ENTRY)
    assert session.closed is False
    session.parse(DOC)
    assert session.has_tree is True
    session.close()
    assert session.closed is True
    session.close()  # idempotent
    for call in (
        lambda: session.parse(DOC),
        lambda: session.parse_with_edit(DOC, 0, 0, 0),
        lambda: session.edit(DOC, 0, 0, 0),
        lambda: session.stats(),
    ):
        with pytest.raises(ParsanolError, match="closed"):
            call()
    for attribute in ("has_tree", "input_len", "memo_len", "compactions"):
        with pytest.raises(ParsanolError, match="closed"):
            getattr(session, attribute)


def test_the_context_manager_closes_the_session() -> None:
    require_session()
    with VmSession(json_artifact(), ENTRY) as session:
        assert session.parse(DOC) == json_artifact().parse(DOC, ENTRY)
        assert session.closed is False
    assert session.closed is True
    with pytest.raises(ParsanolError, match="closed"):
        session.parse(DOC)


def test_input_type_and_encoding_errors() -> None:
    require_session()
    session = VmSession(json_artifact(), ENTRY)
    with pytest.raises(TypeError):
        session.parse(b"{}")
    with pytest.raises(UnicodeEncodeError):
        session.parse("\ud800")
    session.close()


# -- concurrency ------------------------------------------------------------


def test_one_session_is_safe_for_concurrent_parses() -> None:
    """Concurrent calls on ONE session serialize on its lock and all
    answer the fresh-parse tree."""
    require_session()
    artifact = json_artifact()
    session = VmSession(artifact, ENTRY)
    documents = [DOC, '{"a": "b"}', "[]", '{"x": [1, true, null]}', DOC]
    expected = [artifact.parse(text, ENTRY) for text in documents]
    seen: list = [None] * len(documents)
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(documents))

    def worker(index: int) -> None:
        try:
            barrier.wait()
            for _ in range(5):
                tree = session.parse(documents[index])
            seen[index] = tree
        except BaseException as error:  # pragma: no cover - failure reporting
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(documents))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    session.close()
    assert not errors, errors[0]
    assert seen == expected


def test_separate_sessions_parse_and_edit_on_threads() -> None:
    """Each thread opens its own session, parses and edits a document: the
    results equal the fresh parse of every edited text."""
    require_session()
    artifact = json_artifact()
    grammar = artifact._grammar_json(ENTRY)
    expected = artifact.parse(DOC, ENTRY)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []
    results: list[bool] = [False] * 4

    def worker(index: int) -> None:
        try:
            session = VmSession(grammar)
            barrier.wait()
            assert session.parse(DOC) == expected
            find = '"value": [10, 20, 30]'
            replacement = f'"value": [{index}, 20, 30]'
            edited, offset, old_length, new_length = apply_edit(DOC, find, replacement)
            tree = session.parse_with_edit(edited, offset, old_length, new_length)
            assert tree == artifact.parse(edited, ENTRY)
            assert session.stats()["cold"] is False
            session.close()
            results[index] = True
        except BaseException as error:  # pragma: no cover - failure reporting
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors[0]
    assert all(results)
