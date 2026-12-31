"""Grammar inputs for the structured-output adapters: PARG, regex, EBNF/Lark.

The engine's mask oracle (``SessionOracle``, ``mask_open``) runs on a
parsanol artifact (PARG). The serving ecosystems hand backends JSON
Schema, regex, EBNF, or Lark. Until the engine's JSON Schema -> PARG
lowering (parsanol-rs#1227) lands, the adapters accept:

- a **PARG artifact envelope** (JSON text, ``shape ==
  "parsanol-tree/v2"``), used as-is -- the native grammar input, with the
  artifact's checksum verified by the engine at ``mask_open``;
- a **regular expression**, lowered to a one-``Re``-atom artifact
  (:func:`lower_regex`) -- full-match, the semantics the serving stacks
  mean by ``regex``; the pattern is the engine's regex dialect (the Rust
  ``regex`` crate the engine compiles ``Re`` atoms with);
- an **EBNF or Lark** text grammar, lowered to a PARG artifact
  (:func:`lower_grammar`) in the expression subset PARG's own
  ``export("xgrammar")`` (EBNF ``name ::= body``) and
  ``export("llguidance")`` (Lark ``name: body``) emit: string literals,
  character classes, ``/regex/`` terminals, groups, alternation,
  ``?``/``*``/``+``/``{m,n}``, rule references including recursive rules.
  Constructs outside the subset (directives such as ``%import`` /
  ``%ignore``, Lark ``~`` ranges, rule aliases) raise
  :class:`UnsupportedGrammarError` naming them;
- **JSON Schema** through a caller-supplied ``schema_lowering`` hook --
  the seam the engine lowering (rs#1227) plugs into once it ships. With
  no hook, JSON Schema requests raise :class:`UnsupportedGrammarError`
  naming rs#1227.

Every lowered grammar is a checksummed ``parsanol-tree/v2`` artifact the
engine verifies at ``mask_open`` like a compiled artifact, so the
provenance contract is unchanged: a grammar that does not verify never
reaches the mask.
"""

from __future__ import annotations

from ...canonical import canonical_json, checksum_hex
from ..._json_lite import dumps, loads
from ._errors import GrammarSyntaxError, UnsupportedGrammarError

SHAPE = "parsanol-tree/v2"

_JSON_SCHEMA_MSG = (
    "JSON Schema input needs the engine's JSON Schema -> PARG lowering "
    "(parsanol-rs#1227), which this engine build does not ship; send a PARG "
    "artifact, a regex, or an EBNF/Lark grammar, or pass schema_lowering=")


# -- artifact envelopes -----------------------------------------------------


def is_artifact_text(text) -> bool:
    """Whether ``text`` is a PARG artifact envelope (JSON, parsanol-tree/v2)."""
    if not isinstance(text, str):
        return False
    if not text.lstrip().startswith("{"):
        return False
    try:
        value = loads(text)
    except Exception:
        return False
    return isinstance(value, dict) and value.get("shape") == SHAPE


def artifact_envelope(atoms: list[dict], root: int, *, grammar_name: str = "parsanol",
                      entry: str = "main") -> str:
    """A checksummed ``parsanol-tree/v2`` artifact over ``atoms``.

    ``root`` indexes ``atoms``. The envelope is serialized in the
    canonical form and its ``checksum`` is ``sha256:`` over that payload
    (the compiler's rule, :func:`parsanol.canonical.checksum_hex`), so
    the engine verifies a lowered grammar exactly like a compiled one.
    """
    if not atoms:
        raise ValueError("an artifact needs at least one atom")
    if not isinstance(root, int) or isinstance(root, bool) or not (0 <= root < len(atoms)):
        raise ValueError(f"root atom index {root!r} is out of range for {len(atoms)} atoms")
    for index, atom in enumerate(atoms):
        if atom is None:
            raise ValueError(f"unfilled atom placeholder at index {index}")
    envelope = {
        "shape": SHAPE,
        "grammar": grammar_name,
        "version": "0.0.0",
        "binding_version": 1,
        "edition": 2,
        "entries": {
            entry: {
                "root": entry,
                "grammar": {"atoms": atoms, "root": root},
                "bindings": None,
            }
        },
        "default_entry": entry,
    }
    envelope["checksum"] = checksum_hex(envelope)
    return canonical_json(envelope)


# -- regex ------------------------------------------------------------------


def lower_regex(pattern: str, *, grammar_name: str = "regex") -> str:
    """Lower a regular expression to a full-match PARG artifact.

    The pattern goes to the engine's ``Re`` atom verbatim: the engine's
    regex dialect (the Rust ``regex`` crate) decides its meaning. A NUL
    byte is refused (no serving regex dialect supports one); the empty
    pattern lowers to the empty literal (the empty-string language).
    """
    if not isinstance(pattern, str):
        raise TypeError("regex must be a str")
    if "\x00" in pattern:
        raise UnsupportedGrammarError(
            "regex must not contain a NUL character ('\\x00')")
    atom = {"Str": {"pattern": ""}} if pattern == "" else {"Re": {"pattern": pattern}}
    return artifact_envelope([atom], 0, grammar_name=grammar_name)


# -- choices ----------------------------------------------------------------


def lower_choices(choices, *, grammar_name: str = "choice") -> str:
    """Lower a JSON list of choice strings to an alternation of literals."""
    if isinstance(choices, str):
        try:
            choices = loads(choices)
        except Exception as error:
            raise GrammarSyntaxError(f"choice is not valid JSON: {error}") from None
    if not isinstance(choices, (list, tuple)) or not choices:
        raise UnsupportedGrammarError("choice must be a non-empty list of strings")
    atoms: list[dict] = []
    refs: list[int] = []
    for choice in choices:
        if not isinstance(choice, str):
            raise UnsupportedGrammarError(
                f"choice entries must be strings, got {type(choice).__name__}")
        atoms.append({"Str": {"pattern": choice}})
        refs.append(len(atoms) - 1)
    if len(refs) == 1:
        return artifact_envelope(atoms, refs[0], grammar_name=grammar_name)
    atoms.append({"Alternative": {"atoms": refs}})
    return artifact_envelope(atoms, len(atoms) - 1, grammar_name=grammar_name)


# -- EBNF / Lark ------------------------------------------------------------

_NAME_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_NAME_CHARS = _NAME_START | set("0123456789")
_DIGITS = set("0123456789")
_HEX = set("0123456789abcdefABCDEF")
_SIMPLE_ESCAPES = {
    "n": "\n", "r": "\r", "t": "\t", "f": "\f", "b": "\b", "0": "\0",
    "\\": "\\", '"': '"', "'": "'", "/": "/",
}


def _unescape(body: str) -> str:
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            raise GrammarSyntaxError("dangling backslash in a string literal")
        esc = body[i + 1]
        if esc in _SIMPLE_ESCAPES:
            out.append(_SIMPLE_ESCAPES[esc])
            i += 2
            continue
        if esc == "x":
            digits = body[i + 2:i + 4]
            if len(digits) != 2 or any(c not in _HEX for c in digits):
                raise GrammarSyntaxError(
                    f"bad \\x escape in a string literal: {body[i:i + 4]!r}")
            out.append(chr(int(digits, 16)))
            i += 4
            continue
        if esc == "u":
            if i + 2 < n and body[i + 2] == "{":
                end = body.find("}", i + 3)
                if end < 0:
                    raise GrammarSyntaxError("unterminated \\u{...} escape")
                digits = body[i + 3:end]
                try:
                    out.append(chr(int(digits, 16)))
                except ValueError:
                    raise GrammarSyntaxError(
                        f"bad \\u escape in a string literal: {body[i:end + 1]!r}") from None
                i = end + 1
                continue
            digits = body[i + 2:i + 6]
            if len(digits) != 4 or any(c not in _HEX for c in digits):
                raise GrammarSyntaxError(
                    f"bad \\u escape in a string literal: {body[i:i + 6]!r}")
            out.append(chr(int(digits, 16)))
            i += 6
            continue
        raise GrammarSyntaxError(f"unknown escape \\{esc} in a string literal")
    return "".join(out)


def _tokenize(text: str) -> list[tuple[str, str, int]]:
    """Lex EBNF / Lark grammar text into (kind, value, offset) tokens."""
    tokens: list[tuple[str, str, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "#" or (ch == "/" and i + 1 < n and text[i + 1] == "/"):
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/":
            # Lark regex terminal /.../ (escapes kept verbatim for the engine).
            start = i
            i += 1
            body: list[str] = []
            while i < n and text[i] != "/":
                if text[i] == "\\" and i + 1 < n:
                    body.append(text[i])
                    body.append(text[i + 1])
                    i += 2
                    continue
                if text[i] == "\n":
                    raise GrammarSyntaxError(
                        f"unterminated regex terminal at offset {start}")
                body.append(text[i])
                i += 1
            if i >= n:
                raise GrammarSyntaxError(f"unterminated regex terminal at offset {start}")
            i += 1
            tokens.append(("RE", "".join(body), start))
            continue
        if ch == '"' or ch == "'":
            quote = ch
            start = i
            i += 1
            body = []
            while i < n and text[i] != quote:
                if text[i] == "\\":
                    if i + 1 >= n:
                        raise GrammarSyntaxError(
                            f"unterminated string literal at offset {start}")
                    body.append(text[i])
                    body.append(text[i + 1])
                    i += 2
                else:
                    body.append(text[i])
                    i += 1
            if i >= n:
                raise GrammarSyntaxError(f"unterminated string literal at offset {start}")
            i += 1
            tokens.append(("STR", _unescape("".join(body)), start))
            continue
        if ch == "[":
            # Character class: the raw [...] text is the engine Re pattern.
            start = i
            i += 1
            if i < n and text[i] == "^":
                i += 1
            if i < n and text[i] == "]":
                i += 1
            while i < n and text[i] != "]":
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == "\n":
                    raise GrammarSyntaxError(
                        f"unterminated character class at offset {start}")
                i += 1
            if i >= n:
                raise GrammarSyntaxError(f"unterminated character class at offset {start}")
            i += 1
            tokens.append(("CLASS", text[start:i], start))
            continue
        if ch == ":" and text.startswith("::=", i):
            tokens.append(("DEF", "::=", i))
            i += 3
            continue
        single = {
            ":": "COLON", "|": "PIPE", "(": "LPAREN", ")": "RPAREN",
            "?": "QMARK", "*": "STAR", "+": "PLUS", "{": "LBRACE",
            "}": "RBRACE", ",": "COMMA", "!": "BANG",
        }.get(ch)
        if single is not None:
            tokens.append((single, ch, i))
            i += 1
            continue
        if ch == "%":
            start = i
            while i < n and text[i] not in "\r\n":
                i += 1
            directive = text[start:i].strip()
            raise UnsupportedGrammarError(
                f"grammar directive {directive!r} is not supported by the "
                "parsanol adapter lowering (no %import/%ignore/%declare); "
                "inline the terminals or send a PARG artifact")
        if ch == "~":
            raise UnsupportedGrammarError(
                "Lark '~' range repetition is not supported by the parsanol "
                "adapter lowering; spell the repetition with {m,n}")
        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            raise UnsupportedGrammarError(
                "Lark '--' difference is not supported by the parsanol adapter lowering")
        if ch in _DIGITS:
            start = i
            while i < n and text[i] in _DIGITS:
                i += 1
            tokens.append(("INT", text[start:i], start))
            continue
        if ch in _NAME_START:
            start = i
            while i < n and text[i] in _NAME_CHARS:
                i += 1
            tokens.append(("NAME", text[start:i], start))
            continue
        raise GrammarSyntaxError(f"unexpected character {ch!r} at offset {i}")
    tokens.append(("EOF", "", n))
    return tokens


class _Parser:
    """Recursive-descent parser for the EBNF / Lark expression subset."""

    def __init__(self, tokens: list[tuple[str, str, int]]):
        self.tokens = tokens
        self.i = 0
        self.depth = 0

    def peek(self, ahead: int = 0) -> tuple[str, str, int]:
        index = self.i + ahead
        if index >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[index]

    def advance(self) -> tuple[str, str, int]:
        token = self.tokens[self.i]
        self.i += 1
        return token

    def at_rule_start(self) -> bool:
        """At paren depth 0, `NAME :` / `NAME ::=` / `?NAME :` / `!NAME :`
        starts the next rule definition."""
        if self.depth != 0:
            return False
        ahead = 0
        token = self.peek(ahead)
        if token[0] in ("QMARK", "BANG"):
            ahead += 1
            token = self.peek(ahead)
        if token[0] != "NAME":
            return False
        return self.peek(ahead + 1)[0] in ("COLON", "DEF")

    def parse(self) -> tuple[dict[str, object], list[str]]:
        rules: dict[str, object] = {}
        order: list[str] = []
        while self.peek()[0] != "EOF":
            name, body = self._parse_rule()
            if name in rules:
                raise GrammarSyntaxError(f"rule {name!r} is defined more than once")
            rules[name] = body
            order.append(name)
        if not rules:
            raise GrammarSyntaxError("the grammar defines no rules")
        return rules, order

    def _parse_rule(self) -> tuple[str, object]:
        token = self.peek()
        if token[0] in ("QMARK", "BANG"):
            self.advance()
            token = self.peek()
        if token[0] != "NAME":
            raise GrammarSyntaxError(
                f"expected a rule name, got {token[1]!r} at offset {token[2]}")
        name = token[1]
        self.advance()
        separator = self.peek()
        if separator[0] not in ("COLON", "DEF"):
            raise GrammarSyntaxError(
                f"expected ':' or '::=' after rule {name!r}, got "
                f"{separator[1]!r} at offset {separator[2]}")
        self.advance()
        body = self._parse_alt()
        return name, body

    def _parse_alt(self):
        options = [self._parse_seq()]
        while self.peek()[0] == "PIPE":
            self.advance()
            options.append(self._parse_seq())
        return options[0] if len(options) == 1 else ("alt", options)

    def _parse_seq(self):
        items = []
        while True:
            token = self.peek()
            if token[0] in ("PIPE", "RPAREN", "EOF"):
                break
            if self.at_rule_start():
                break
            items.append(self._parse_postfix())
        if not items:
            return ("lit", "")
        return items[0] if len(items) == 1 else ("seq", items)

    def _parse_postfix(self):
        atom = self._parse_atom()
        token = self.peek()
        if token[0] == "QMARK":
            if self.at_rule_start():
                return atom  # a `?next_rule:` prefix, not a quantifier
            self.advance()
            return ("rep", atom, 0, 1)
        if token[0] == "STAR":
            self.advance()
            return ("rep", atom, 0, None)
        if token[0] == "PLUS":
            self.advance()
            return ("rep", atom, 1, None)
        if token[0] == "LBRACE":
            self.advance()
            low_token = self.peek()
            if low_token[0] != "INT":
                raise GrammarSyntaxError(
                    f"expected a repeat count after '{{', got {low_token[1]!r} "
                    f"at offset {low_token[2]}")
            low = int(self.advance()[1])
            high = low
            if self.peek()[0] == "COMMA":
                self.advance()
                if self.peek()[0] == "INT":
                    high = int(self.advance()[1])
                else:
                    high = None
                if high is not None and high < low:
                    raise GrammarSyntaxError(
                        f"repeat range {{{low},{high}}} has its upper bound below its lower bound")
            closing = self.peek()
            if closing[0] != "RBRACE":
                raise GrammarSyntaxError(
                    f"expected '}}' to close a repeat count, got {closing[1]!r} "
                    f"at offset {closing[2]}")
            self.advance()
            return ("rep", atom, low, high)
        return atom

    def _parse_atom(self):
        token = self.peek()
        kind = token[0]
        if kind == "LPAREN":
            self.advance()
            self.depth += 1
            try:
                inner = self._parse_alt()
            finally:
                self.depth -= 1
            closing = self.peek()
            if closing[0] != "RPAREN":
                raise GrammarSyntaxError(
                    f"expected ')' to close a group, got {closing[1]!r} "
                    f"at offset {closing[2]}")
            self.advance()
            return inner
        if kind == "STR":
            self.advance()
            return ("lit", token[1])
        if kind == "RE":
            self.advance()
            return ("re", token[1])
        if kind == "CLASS":
            self.advance()
            return ("re", token[1])
        if kind == "NAME":
            self.advance()
            return ("ref", token[1])
        raise GrammarSyntaxError(
            f"expected a grammar term, got {token[1]!r} at offset {token[2]}")


def _compile_grammar(rules: dict[str, object], order: list[str], *,
                     grammar_name: str) -> str:
    """Emit the PARG atoms for a parsed grammar and its checksummed artifact."""
    start = "start" if "start" in rules else order[0]
    atoms: list[dict | None] = []
    rule_atom: dict[str, int] = {}
    for name in order:
        rule_atom[name] = len(atoms)
        atoms.append(None)

    def emit(node) -> int:
        kind = node[0]
        if kind == "lit":
            atoms.append({"Str": {"pattern": node[1]}})
        elif kind == "re":
            atoms.append({"Re": {"pattern": node[1]}})
        elif kind == "ref":
            target = rule_atom.get(node[1])
            if target is None:
                raise GrammarSyntaxError(f"undefined rule {node[1]!r}")
            atoms.append({"Entity": {"atom": target}})
        elif kind == "seq":
            children = [emit(child) for child in node[1]]
            if not children:
                atoms.append({"Str": {"pattern": ""}})
            elif len(children) == 1:
                return children[0]
            else:
                atoms.append({"Sequence": {"atoms": children}})
        elif kind == "alt":
            children = [emit(child) for child in node[1]]
            if len(children) == 1:
                return children[0]
            atoms.append({"Alternative": {"atoms": children}})
        elif kind == "rep":
            child = emit(node[1])
            low, high = node[2], node[3]
            tag = "Maybe" if (low == 0 and high == 1) else "Repetition"
            atoms.append({"Repetition": {"atom": child, "min": low, "max": high, "tag": tag}})
        else:  # pragma: no cover - parser emits only the kinds above
            raise GrammarSyntaxError(f"unknown grammar node {kind!r}")
        return len(atoms) - 1

    for name in order:
        body = emit(rules[name])
        atoms[rule_atom[name]] = {"Named": {"name": name, "atom": body}}
    return artifact_envelope(atoms, rule_atom[start], grammar_name=grammar_name)


def lower_text_grammar(text: str, *, grammar_name: str = "grammar") -> str:
    """Lower EBNF or Lark grammar text to a checksummed PARG artifact.

    Accepts both ``name ::= body`` (EBNF, PARG's xgrammar export) and
    ``name: body`` (Lark, PARG's llguidance export) rule syntax; the root
    rule is ``start`` when defined, otherwise the first rule. The text must
    not be a PARG artifact (use :func:`lower_grammar` to accept both).
    """
    if not isinstance(text, str):
        raise TypeError("grammar text must be a str")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            value = loads(text)
        except Exception:
            value = None
        if isinstance(value, dict) and value.get("shape") != SHAPE:
            raise UnsupportedGrammarError(
                "a JSON grammar spec is not accepted here: send a PARG "
                "artifact envelope (parsanol-tree/v2), a regex, or EBNF/Lark "
                "text; JSON Schema lowering needs parsanol-rs#1227")
    rules, order = _Parser(_tokenize(text)).parse()
    return _compile_grammar(rules, order, grammar_name=grammar_name)


def lower_grammar(spec: str, *, grammar_name: str = "grammar") -> str:
    """A grammar spec: a PARG artifact (returned as-is) or EBNF/Lark text."""
    if not isinstance(spec, str):
        raise TypeError("grammar spec must be a str")
    if is_artifact_text(spec):
        return spec
    return lower_text_grammar(spec, grammar_name=grammar_name)


def lower_json_schema(schema, *, schema_lowering=None) -> str:
    """Lower a JSON Schema through the caller's ``schema_lowering`` hook.

    The hook receives the schema as JSON text and returns a PARG artifact
    envelope (JSON text). Without a hook the request is refused naming the
    engine issue (parsanol-rs#1227).
    """
    if schema_lowering is None:
        raise UnsupportedGrammarError(_JSON_SCHEMA_MSG)
    text = schema if isinstance(schema, str) else dumps(schema)
    result = schema_lowering(text)
    if not isinstance(result, str):
        raise TypeError(
            "schema_lowering must return a PARG artifact envelope as JSON text, "
            f"got {type(result).__name__}")
    if not is_artifact_text(result):
        raise GrammarSyntaxError(
            "schema_lowering returned text that is not a parsanol-tree/v2 artifact envelope")
    return result
