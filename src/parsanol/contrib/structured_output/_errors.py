"""Errors raised by the structured-output adapters.

All of them subclass ``ValueError`` so the serving stacks' request-error
paths (vLLM's ``VLLMValidationError`` handling, SGLang's invalid-grammar
path) treat a bad grammar or token as a bad request, not a server fault.
"""

from __future__ import annotations


class StructuredOutputError(ValueError):
    """Base class for adapter-side structured-output errors."""


class UnsupportedGrammarError(StructuredOutputError):
    """A request type or grammar construct the adapter cannot lower (yet).

    The message names the construct. JSON Schema requests raise this while
    the engine's JSON Schema -> PARG lowering (parsanol-rs#1227) is not
    available, unless the caller supplies ``schema_lowering``.
    """


class GrammarSyntaxError(StructuredOutputError):
    """Grammar text that does not parse in the accepted EBNF/Lark subset."""


class TokenRejectedError(StructuredOutputError):
    """A token the grammar's current mask does not allow."""
