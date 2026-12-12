"""The normative text export through the C ABI (parsanol-rs#902): the
ABNF/EBNF rendering is the engine's, so the Python runtime reads back the
Rust tier's own bytes instead of porting the renderer.

The golden fixture is the Rust tier's (parsanol-rs
parsanol/tests/parg_export_text.rs), verbatim: the source sits beside the
baked envelope, and the ABNF and EBNF below are the bytes every runtime
pins.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from parsanol import PargArtifact, _ffi
from parsanol._ffi import ParsanolError

FIXTURES = Path(__file__).resolve().parent / "fixtures"
GOLDEN = FIXTURES / "golden_export.json"
# The grammar whose positive lookahead no normative text can spell.
LOOKAHEAD = FIXTURES / "export_text_lookahead.json"

# The golden ABNF, checksum line blanked: the Rust tier's pin, byte-exact.
GOLDEN_ABNF = """\
; normative ABNF export of a sealed PARG artifact.
; grammar: GoldenExport
; version: 2.3.1
CHECKSUM
; captures and bindings are schema data of the artifact, not part of this text.
; default entry: row
; entry row

; the skip declaration: trivia injected between tokens.
skip = ws
; word = lowercase letters and digits, at least two.
word = 2*( %x61-7a / %x30-39 )
; item = a word or a quoted span.
item = word / %x22 *%x20-21 %x22
; mode = the case-insensitive keyword, one of off/on.
mode = %i"on" / %i"off"
; row = items joined by commas, optionally followed by a bang.
row = item *( "," item ) [ "!" ] mode
; ws = whitespace between tokens.
ws = 1*( %x20 / %x9 )
"""

# The golden EBNF, checksum line blanked: the Rust tier's pin, byte-exact.
GOLDEN_EBNF = """\
/* normative EBNF export of a sealed PARG artifact. */
/* grammar: GoldenExport */
/* version: 2.3.1 */
CHECKSUM
/* captures and bindings are schema data of the artifact, not part of this text. */
/* default entry: row */
/* entry row */

/* the skip declaration: trivia injected between tokens. */
skip ::= ws
/* word = lowercase letters and digits, at least two. */
word ::= ( [#x61-#x7a] | [#x30-#x39] ) ( [#x61-#x7a] | [#x30-#x39] ) ( [#x61-#x7a] | [#x30-#x39] )*
/* item = a word or a quoted span. */
item ::= word | [#x22] [#x20-#x21]* [#x22]
/* mode = the case-insensitive keyword, one of off/on. */
mode ::= ( "O" / "o" ) ( "N" / "n" ) | ( "O" / "o" ) ( "F" / "f" ) ( "F" / "f" )
/* row = items joined by commas, optionally followed by a bang. */
row ::= item ( "," item )* "!"? mode
/* ws = whitespace between tokens. */
ws ::= ( [#x20] | [#x9] )+
"""


def require_text_export() -> None:
    if not hasattr(_ffi.load(), "parsanol_parg_export_text"):
        pytest.skip(
            "the loaded libparsanol lacks parsanol_parg_export_text "
            "(the normative text export ABI, parsanol-rs#902)"
        )


def strip_checksum(text: str) -> str:
    """The pins compare the text with its checksum line blanked -- the Rust
    tier's own law: the line is producer-pinned (it covers the compiler
    version). The header example below pins the line's presence itself."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return "\n".join(
        "CHECKSUM" if line.startswith(("; artifact checksum:", "/* artifact checksum:")) else line
        for line in lines
    ) + "\n"


@pytest.fixture(scope="module")
def artifact() -> PargArtifact:
    return PargArtifact(GOLDEN.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# The pins: the Rust tier's bytes, in both dialects.
# ---------------------------------------------------------------------------


def test_the_abnf_is_the_rust_tiers_pinned_text(artifact: PargArtifact) -> None:
    require_text_export()
    assert strip_checksum(artifact.export_text("abnf")) == GOLDEN_ABNF


def test_the_ebnf_is_the_rust_tiers_pinned_text(artifact: PargArtifact) -> None:
    require_text_export()
    assert strip_checksum(artifact.export_text("ebnf")) == GOLDEN_EBNF


def test_the_header_pins_the_loaded_artifacts_checksum(artifact: PargArtifact) -> None:
    require_text_export()
    # The checksum line carries the identity of the artifact the text was
    # rendered from, so it is compared in place, not blanked.
    checksum = artifact.envelope["checksum"]
    abnf = artifact.export_text("abnf")
    assert f"; artifact checksum: {checksum}\n" in abnf
    assert "; grammar: GoldenExport\n" in abnf
    assert "; version: 2.3.1\n" in abnf
    assert "; default entry: row\n" in abnf
    assert "; entry row\n" in abnf
    # The EBNF dialect carries the same facts in its own comments.
    assert f"/* artifact checksum: {checksum} */" in artifact.export_text("ebnf")


def test_a_packed_load_renders_the_json_loads_bytes() -> None:
    require_text_export()
    text = GOLDEN.read_text(encoding="utf-8")
    json_load = PargArtifact(text)
    packed_load = PargArtifact.from_bytes(PargArtifact.pack(text))
    try:
        for format in ("abnf", "ebnf"):
            rendered = json_load.export_text(format)
            assert json_load.export_text(format) == rendered, "a second render diverges"
            assert packed_load.export_text(format) == rendered, "the packed load renders other text"
    finally:
        json_load.close()
        packed_load.close()


# ---------------------------------------------------------------------------
# The refusals: named, never silently dropped.
# ---------------------------------------------------------------------------


def test_a_construct_no_dialect_spells_is_refused_by_name() -> None:
    require_text_export()
    lookahead = PargArtifact(LOOKAHEAD.read_text(encoding="utf-8"))
    try:
        for format, dialect in (("abnf", "abnf text export:"), ("ebnf", "ebnf text export:")):
            with pytest.raises(ParsanolError, match=r"a positive lookahead \(&x\)") as raised:
                lookahead.export_text(format)
            assert str(raised.value).startswith(dialect)
    finally:
        lookahead.close()


def test_an_unknown_format_is_refused_before_the_engine(artifact: PargArtifact) -> None:
    # The wrapper validates the argument; the door below hands the engine's
    # own refusal back.
    with pytest.raises(ValueError, match="format must be 'abnf' or 'ebnf'"):
        artifact.export_text("gbnf")


def test_the_door_refuses_an_unknown_format_in_the_engines_words(artifact: PargArtifact) -> None:
    require_text_export()
    with pytest.raises(ParsanolError, match='unknown text format "gbnf" \\(supported: abnf, ebnf\\)'):
        _ffi.export_text(artifact.envelope_text, "gbnf")


def test_the_door_names_a_malformed_envelope() -> None:
    require_text_export()
    with pytest.raises(ParsanolError, match="envelope is not valid JSON: "):
        _ffi.export_text("{", "abnf")
