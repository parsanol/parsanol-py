"""Schema-version validation at load (rs#1007; parsanol-python#140).

Absent or null is a legacy artifact (accepted); a present field must be
MAJOR.MINOR.PATCH and its major must match what this runtime loads.
Mirrors the engine check and the Ruby loader; the fixture is re-stamped
per value with a valid checksum (schema_version is a checksummed field)."""

import json
from pathlib import Path

import pytest

from parsanol import PargArtifact, SchemaVersionError
from parsanol.canonical import checksum_hex

FIXTURE = Path(__file__).parent / "fixtures" / "editions" / "base.json"

ACCEPT = {"v1_0_0": "1.0.0", "v1_9_9": "1.9.9", "null": None}
REJECT = {
    "major2": "2.0.0",
    "major0": "0.9.0",
    "missing_patch": "1.2",
    "extra_component": "1.0.0.0",
    "prefix_v": "v1.0.0",
    "leading_space": " 1.0.0",
    "empty": "",
    "number": 1,
}


def stamped(tmp_path: Path, tag: str, value) -> Path:
    envelope = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if tag == "absent":
        envelope.pop("schema_version", None)
    else:
        envelope["schema_version"] = value
    envelope["checksum"] = checksum_hex(
        {k: v for k, v in envelope.items() if k != "checksum"}
    )
    out = tmp_path / f"sv_{tag}.json"
    out.write_text(json.dumps(envelope), encoding="utf-8")
    return out


@pytest.mark.parametrize("tag", sorted(ACCEPT))
def test_accepts_known_schema_versions(tmp_path, tag):
    artifact = PargArtifact.from_path(stamped(tmp_path, tag, ACCEPT[tag]))
    assert artifact.edition == 1


def test_accepts_absent_schema_version(tmp_path):
    artifact = PargArtifact.from_path(stamped(tmp_path, "absent", None))
    assert artifact.edition == 1


@pytest.mark.parametrize("tag", sorted(REJECT))
def test_rejects_unsupported_schema_versions(tmp_path, tag):
    with pytest.raises(SchemaVersionError, match="schema_version"):
        PargArtifact.from_path(stamped(tmp_path, tag, REJECT[tag]))


def test_schema_version_error_is_a_value_error():
    assert issubclass(SchemaVersionError, ValueError)
