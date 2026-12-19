"""Runtime parity fixtures (parsanol-python#140).

Shared conformance cases for features the engine carries: state atoms,
Unicode boundaries/lookbehind/classes, and large-input stack safety.
The artifacts are baked by the reference compiler and replayed through
the native C ABI exactly as the Rust engine's conformance gate does."""

from __future__ import annotations

from pathlib import Path

import pytest

from parsanol import PargArtifact, ParsanolError
from parsanol.artifact import ParseFailed

FIXTURES = Path(__file__).parent / "fixtures"

PARITY_ARTIFACTS = [
    "unicode_word_boundary.json",
    "unicode_lookbehind.json",
    "unicode_classes.json",
    "state_atoms.json",
]


@pytest.mark.parametrize("name", PARITY_ARTIFACTS)
def test_parity_artifact_replays(name):
    artifact = PargArtifact.from_path(FIXTURES / name)
    run = artifact.run_tests()
    assert run.total > 0
    assert not run.failures, f"{name}: {run.failures}"


def test_state_atoms_parse_and_reject():
    artifact = PargArtifact.from_path(FIXTURES / "state_atoms.json")
    assert artifact.parse("a", "t") is not None
    with pytest.raises(ParseFailed):
        artifact.parse("b", "t")


def test_large_input_parses_on_the_parser_stack():
    artifact = PargArtifact.from_path(FIXTURES / "constrain_json.json")
    text = "[" + ",".join(str(i) for i in range(20000)) + "]"
    shape = artifact.parse(text, "main")
    assert shape is not None


def test_deep_nesting_is_a_typed_error_not_a_stack_crash():
    artifact = PargArtifact.from_path(FIXTURES / "constrain_json.json")
    text = "[" * 5000 + "1" + "]" * 5000
    with pytest.raises(ParsanolError, match="Recursion limit"):
        artifact.parse(text, "main")
