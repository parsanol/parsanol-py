"""Structured parse diagnostics parity (parsanol-python#140 / rs#1010).

The shared fixture `tests/fixtures/parg_diagnostics_parity.json` is
mirrored in parsanol-rs and parsanol-ruby; the artifact beside it was
compiled by the Rust PARG frontend so the grammar bytes match the
reference. The Python runtime's failure wire must carry the same
diagnostic fields (code, offset, line, column, expected, rule_path,
message, severity) as the Rust artifact path, byte-for-byte."""

import json
from pathlib import Path

import pytest

from parsanol import PargArtifact

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = json.loads((FIXTURES / "parg_diagnostics_parity.json").read_text(encoding="utf-8"))
ARTIFACT_TEXT = (FIXTURES / "parg_diagnostics_parity.artifact.json").read_text(
    encoding="utf-8"
)

DIAGNOSTIC_FIELDS = (
    "code", "offset", "line", "column", "expected", "rule_path",
    "message", "severity",
)


@pytest.fixture(scope="module")
def artifact() -> PargArtifact:
    return PargArtifact(ARTIFACT_TEXT)


@pytest.mark.parametrize(
    "case", FIXTURE["cases"], ids=lambda case: case["name"]
)
def test_parse_wire_matches_the_shared_diagnostic(artifact, case):
    wire = artifact.parse_wire(case["input"], FIXTURE["entry"])
    got = {key: wire.get(key) for key in DIAGNOSTIC_FIELDS}
    assert got == case["diagnostic"]
