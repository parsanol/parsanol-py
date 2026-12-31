"""Grammar lowering for the structured-output adapters (py#198).

Covers the front doors the adapters accept until the engine's JSON Schema
-> PARG lowering (rs#1227) lands: PARG artifacts, regex, EBNF (PARG's
xgrammar export) and Lark (PARG's llguidance export), each lowered to a
checksummed ``parsanol-tree/v2`` artifact the engine verifies at
``mask_open``. The mask assertions run the real engine over the lowered
artifact; the two differential tests lower the artifact's OWN export back
to PARG and compare the masks with the original at every step.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from parsanol import PargArtifact
from parsanol._ffi import mask_available
from parsanol.contrib.structured_output import (
    GrammarSyntaxError,
    ParsanolMaskSession,
    UnsupportedGrammarError,
    artifact_envelope,
    is_artifact_text,
    lower_choices,
    lower_grammar,
    lower_json_schema,
    lower_regex,
    lower_text_grammar,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ISBN = FIXTURES / "constrain_isbn.json"
JSON = FIXTURES / "constrain_json.json"

ISBN_VOCAB = [(1, "ISBN"), (2, " "), (3, ":"), (4, "0"), (5, "9"), (6, "7"),
              (7, "8"), (8, "-"), (9, "X"), (10, "978"), (11, "-0")]
DIGIT_VOCAB = [(i, str(i)) for i in range(10)] + [(10, "x")]


def require_mask() -> None:
    if not mask_available():
        pytest.skip("the loaded libparsanol lacks the rs#530 mask exports")


def allowed(session: ParsanolMaskSession, ids) -> list[int]:
    return [token_id for token_id in ids if session.is_allowed(token_id)]


def test_is_artifact_text() -> None:
    require_mask()
    text = ISBN.read_text(encoding="utf-8")
    assert is_artifact_text(text)
    assert is_artifact_text("  \n" + text)
    assert not is_artifact_text('{"shape": "something-else"}')
    assert not is_artifact_text("start: \"a\"")
    assert not is_artifact_text("[1, 2]")
    assert not is_artifact_text("{not json")
    assert not is_artifact_text(None)


def test_artifact_envelope_verifies_and_runs() -> None:
    require_mask()
    text = artifact_envelope([{"Str": {"pattern": "ab"}}], 0, grammar_name="T")
    artifact = PargArtifact(text)
    assert artifact.parse("ab", "main")
    with pytest.raises(Exception):
        artifact.parse("a", "main")
    with pytest.raises(ValueError):
        artifact_envelope([], 0)
    with pytest.raises(ValueError):
        artifact_envelope([{"Str": {"pattern": "a"}}], 3)
    with pytest.raises(ValueError):
        artifact_envelope([None], 0)


def test_regex_lowering_masks() -> None:
    require_mask()
    text = lower_regex("[0-9]+")
    assert is_artifact_text(text)
    assert lower_grammar(text) == text  # an artifact passes through
    session = ParsanolMaskSession(text, "main", vocab=DIGIT_VOCAB)
    try:
        assert allowed(session, range(11)) == list(range(10)), "digits only"
        assert session.accept_token(1) is False
        assert session.prefix == "1"
        assert allowed(session, range(11)) == list(range(10))
        assert session.accept_tokens([2, 3]) is True
        assert session.prefix == "123"
        assert session.is_accepting() is True
        assert session.accept_tokens([10]) is False, "x cannot extend [0-9]+"
    finally:
        session.close()


def test_regex_empty_lowers_to_the_empty_string_language() -> None:
    require_mask()
    text = lower_regex("")
    artifact = PargArtifact(text)
    assert artifact.parse("", "main")
    with pytest.raises(Exception):
        artifact.parse("a", "main")
    session = ParsanolMaskSession(text, "main", vocab=[(0, "a")])
    try:
        assert allowed(session, [0]) == []
    finally:
        session.close()


def test_regex_rejects_nul_and_non_str() -> None:
    with pytest.raises(UnsupportedGrammarError, match="NUL"):
        lower_regex("a\x00b")
    with pytest.raises(TypeError):
        lower_regex(42)


def test_choices_lowering() -> None:
    require_mask()
    text = lower_choices('["yes", "no"]')
    session = ParsanolMaskSession(
        text, "main", vocab=[(0, "yes"), (1, "no"), (2, "maybe")])
    try:
        assert allowed(session, [0, 1, 2]) == [0, 1]
        assert session.accept_token(0) is True
        text = lower_choices(["only"])
        assert PargArtifact(text).parse("only", "main")
    finally:
        session.close()
    with pytest.raises(UnsupportedGrammarError, match="non-empty"):
        lower_choices([])
    with pytest.raises(UnsupportedGrammarError, match="strings"):
        lower_choices("[1]")


def _walk_equals(original: PargArtifact, entry: str, vocab, lowered_text: str,
                 steps: int) -> int:
    left = ParsanolMaskSession(original.envelope_text, entry, vocab=vocab)
    right = ParsanolMaskSession(lowered_text, "main", vocab=vocab)
    walked = 0
    try:
        for _ in range(steps):
            assert left.mask_wire() == right.mask_wire(), (
                f"masks diverge at {left.prefix!r}")
            ids = [token_id for token_id, _ in vocab
                   if left.is_allowed(token_id)]
            if not ids:
                break
            token_id = min(ids)
            left.accept_token(token_id)
            right.accept_token(token_id)
            walked += 1
    finally:
        left.close()
        right.close()
    assert walked > 0
    return walked


def test_xgrammar_export_lowers_to_the_same_masks() -> None:
    require_mask()
    isbn = PargArtifact.from_path(ISBN)
    lowered = lower_grammar(isbn.export("xgrammar"))
    assert _walk_equals(isbn, "identifier", ISBN_VOCAB, lowered, steps=20) >= 8


def test_llguidance_export_lowers_to_the_same_masks() -> None:
    require_mask()
    isbn = PargArtifact.from_path(ISBN)
    lowered = lower_grammar(isbn.export("llguidance"))
    assert _walk_equals(isbn, "identifier", ISBN_VOCAB, lowered, steps=20) >= 8


def test_lark_rules_references_and_recursion() -> None:
    require_mask()
    vocab = [(0, "["), (1, "]"), (2, "a"), (3, ","), (4, "[a]")]
    text = lower_grammar('start: "[" items? "]"\nitems: item ("," item)*\nitem: "a" | start')
    session = ParsanolMaskSession(text, "main", vocab=vocab)
    try:
        assert allowed(session, range(5)) == [0, 4], "a [ or a whole [a]"
        assert PargArtifact(text).parse("[a,[a]]", "main")
        assert PargArtifact(text).parse("[]", "main")
        with pytest.raises(Exception):
            PargArtifact(text).parse("[", "main")
    finally:
        session.close()


def test_ebnf_and_lark_quantifiers() -> None:
    require_mask()
    vocab = [(0, "a"), (1, "aa"), (2, "aaa"), (3, "aaaa")]
    # the engine's oracle is terminal-granular: a repetition of a literal
    # terminal extends on any token that completes at least one repetition
    ebnf = lower_grammar('start ::= "a"{2,3}')
    session = ParsanolMaskSession(ebnf, "main", vocab=vocab)
    try:
        assert allowed(session, range(4)) == [0, 1, 2, 3]
        assert session.accept_tokens([1]) is True  # "aa" is a complete match
        assert session.is_accepting() is True
        assert session.is_terminated() is False
        assert session.accept_tokens([0]) is True  # "aaa": the mask drains → terminated
        assert session.prefix == "aaa"
        assert session.is_terminated() is True
    finally:
        session.close()
    # a literal alternation is atomic: only whole-terminal tokens are allowed
    alternation = lower_grammar('start ::= "aa" | "aaa"')
    session = ParsanolMaskSession(alternation, "main", vocab=vocab)
    try:
        assert allowed(session, range(4)) == [1, 2]
    finally:
        session.close()
    lark = 'start: "a"+'
    session = ParsanolMaskSession(lower_grammar(lark), "main", vocab=vocab)
    try:
        assert allowed(session, range(4)) == [0, 1, 2, 3]
    finally:
        session.close()


def test_ebnf_character_class_and_regex_terminal() -> None:
    require_mask()
    vocab = [(0, "A"), (1, "5"), (2, "z")]
    ebnf = lower_grammar('start ::= [A-Z0-9]+')
    session = ParsanolMaskSession(ebnf, "main", vocab=vocab)
    try:
        assert allowed(session, range(3)) == [0, 1]
    finally:
        session.close()
    lark = "start: /[0-9]+/"
    session = ParsanolMaskSession(lower_grammar(lark), "main", vocab=vocab)
    try:
        assert allowed(session, range(3)) == [1]
    finally:
        session.close()


def test_lark_single_quoted_literals_and_unicode_escapes() -> None:
    require_mask()
    text = lower_grammar("start: 'a' '\\u00e9' '\\n'")
    vocab = [(0, "a"), (1, "é"), (2, "\n"), (3, "aé\n"), (4, "x")]
    session = ParsanolMaskSession(text, "main", vocab=vocab)
    try:
        assert allowed(session, range(5)) == [0, 3]
    finally:
        session.close()


def test_syntax_errors_are_named() -> None:
    with pytest.raises(GrammarSyntaxError):
        lower_text_grammar('start "a"')
    with pytest.raises(GrammarSyntaxError, match="undefined rule"):
        lower_text_grammar('start: missing')
    with pytest.raises(GrammarSyntaxError, match="more than once"):
        lower_text_grammar('start: "a"\nstart: "b"')
    with pytest.raises(GrammarSyntaxError, match="unterminated string"):
        lower_text_grammar('start: "a')
    with pytest.raises(GrammarSyntaxError, match="unterminated character class"):
        lower_text_grammar('start: [a-z')
    with pytest.raises(GrammarSyntaxError, match="unterminated regex"):
        lower_text_grammar('start: /ab')
    with pytest.raises(GrammarSyntaxError, match="unknown escape"):
        lower_text_grammar('start: "\\q"')
    with pytest.raises(GrammarSyntaxError, match="no rules"):
        lower_text_grammar("")
    with pytest.raises(GrammarSyntaxError, match="upper bound"):
        lower_text_grammar('start: "a"{3,1}')


def test_unsupported_constructs_are_named() -> None:
    with pytest.raises(UnsupportedGrammarError, match="%import"):
        lower_text_grammar('%import common.WS\nstart: "a"')
    with pytest.raises(UnsupportedGrammarError, match="~"):
        lower_text_grammar('start: "a" ~ 2..3')
    with pytest.raises(UnsupportedGrammarError, match="1227"):
        lower_grammar('{"type": "object", "properties": {}}')
    with pytest.raises(UnsupportedGrammarError, match="directive"):
        lower_grammar("start: %x")


def test_json_schema_hook() -> None:
    lowered = lower_regex("[0-9]+")
    seen = []

    def hook(schema_text: str) -> str:
        seen.append(schema_text)
        return lowered

    assert lower_json_schema('{"type": "string"}', schema_lowering=hook) == lowered
    assert seen == ['{"type": "string"}']
    with pytest.raises(UnsupportedGrammarError, match="1227"):
        lower_json_schema('{"type": "string"}')
    with pytest.raises(TypeError, match="must return"):
        lower_json_schema("{}", schema_lowering=lambda _s: 42)
    with pytest.raises(GrammarSyntaxError, match="parsanol-tree/v2"):
        lower_json_schema("{}", schema_lowering=lambda _s: '{"shape": "other"}')
