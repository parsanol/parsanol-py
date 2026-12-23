"""A thin JSON reader over CPython's C scanner, without importing `json`.

The load lane (`import parsanol` + `PargArtifact.from_path`) decodes one
small envelope with `loads`. The stdlib `json` package costs ~4 ms of CPU
on a cold CPython 3.10 interpreter -- nearly all of it `re` (through
`json.decoder`/`json.scanner`) -- for a 9 KB artifact. CPython's `_json`
extension (0.03 ms to import) exposes the very scanner `json` itself
uses (`make_scanner`, `scanstring`); this module wires the ~40 lines of
container decoding `json.decoder.JSONObject`/`JSONArray` around it.

Only `loads(str)` takes the fast path. Anything else (bytes input, a
malformed document, or a Python without `_json`) falls back to stdlib
`json` so the accepted input set and the raised exception are exactly
`json.loads`'s. `dumps` is stdlib `json.dumps`, imported on first call:
the load lane never dumps.
"""

from __future__ import annotations

try:
    from _json import make_scanner as _make_scanner
    from _json import scanstring as _scanstring
except ImportError:  # pragma: no cover - non-CPython: the stdlib path only
    _make_scanner = None
    _scanstring = None

_WHITESPACE = " \t\n\r"
_CONSTANTS = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf")}


def _skip_whitespace(text: str, end: int) -> int:
    length = len(text)
    while end < length and text[end] in _WHITESPACE:
        end += 1
    return end


def _parse_object(s_and_end, strict, scan_once, object_hook, object_pairs_hook, memo=None):
    text, end = s_and_end
    length = len(text)
    if memo is None:
        memo = {}
    memo_get = memo.setdefault
    end = _skip_whitespace(text, end)
    if end < length and text[end] == "}":
        return {}, end + 1
    result = {}
    while True:
        if end >= length or text[end] != '"':
            raise ValueError("Expecting property name enclosed in double quotes")
        key, end = _scanstring(text, end + 1, strict)
        key = memo_get(key, key)
        end = _skip_whitespace(text, end)
        if end >= length or text[end] != ":":
            raise ValueError("Expecting ':' delimiter")
        end = _skip_whitespace(text, end + 1)
        try:
            value, end = scan_once(text, end)
        except StopIteration:
            raise ValueError("Expecting value") from None
        result[key] = value
        end = _skip_whitespace(text, end)
        if end >= length:
            raise ValueError("Expecting ',' delimiter")
        ch = text[end]
        if ch == "}":
            return result, end + 1
        if ch != ",":
            raise ValueError("Expecting ',' delimiter")
        end = _skip_whitespace(text, end + 1)


def _parse_array(s_and_end, scan_once, array_hook=None):
    text, end = s_and_end
    length = len(text)
    end = _skip_whitespace(text, end)
    if end < length and text[end] == "]":
        return (array_hook([]) if array_hook is not None else []), end + 1
    result = []
    while True:
        try:
            value, end = scan_once(text, end)
        except StopIteration:
            raise ValueError("Expecting value") from None
        result.append(value)
        end = _skip_whitespace(text, end)
        if end >= length:
            raise ValueError("Expecting ',' delimiter")
        ch = text[end]
        if ch == "]":
            return (array_hook(result) if array_hook is not None else result), end + 1
        if ch != ",":
            raise ValueError("Expecting ',' delimiter")
        end = _skip_whitespace(text, end + 1)


class _Context:
    pass


_CONTEXT = _Context()
_CONTEXT.parse_string = _scanstring
_CONTEXT.parse_object = _parse_object
_CONTEXT.parse_array = _parse_array
_CONTEXT.parse_int = int
_CONTEXT.parse_float = float
_CONTEXT.parse_constant = _CONSTANTS.__getitem__
_CONTEXT.strict = True
_CONTEXT.object_hook = None
_CONTEXT.object_pairs_hook = None
# Python 3.15's json decoder gained `array_hook` (the scanner reads it
# from the context and passes it to parse_array).
_CONTEXT.array_hook = None
_CONTEXT.memo = {}
_SCAN_ONCE = _make_scanner(_CONTEXT) if _make_scanner is not None else None


def _stdlib_loads(text):
    from json import loads as stdlib_loads

    return stdlib_loads(text)


def loads(text):
    """`json.loads` for a str document, over the C scanner `json` uses."""
    if _SCAN_ONCE is None or not isinstance(text, str):
        return _stdlib_loads(text)
    try:
        value, end = _SCAN_ONCE(text, _skip_whitespace(text, 0))
        if _skip_whitespace(text, end) != len(text):
            raise ValueError("Extra data")
        return value
    except Exception:
        # Malformed input (or a `_json` error path that needs the stdlib's
        # exception class to be initialized): let `json.loads` decide, so
        # the refusal and its message are exactly the stdlib's.
        return _stdlib_loads(text)


def dumps(value, **kwargs):
    """`json.dumps`, imported on first use (the load lane never dumps)."""
    from json import dumps as stdlib_dumps

    return stdlib_dumps(value, **kwargs)
