#!/usr/bin/env bash
# Assert the vendored engine asks for no glibc symbol newer than 2.17.
#
# A wheel tagged manylinux2014 / manylinux_2_17 must run on glibc 2.17,
# so a manylinux2014 wheel's libparsanol.so may only reference GLIBC_
# symbol versions up to 2.17. The engine is built inside a glibc 2.17
# userland (or against the rust-cross glibc 2.17 sysroot), which bounds
# the link; this check turns that assumption into a build failure
# instead of a silently mis-tagged wheel.
set -euo pipefail

so="${1:-src/parsanol/lib/libparsanol.so}"
# The rust-cross cross images alias the bare `readelf` to the TARGET
# architecture's binutils (qemu would have to run it), so prefer the
# prefixed tool they name in TARGET_READELF; the native manylinux
# containers have no TARGET_READELF and a host `readelf`.
readelf_bin="${PARSANOL_READELF:-${TARGET_READELF:-readelf}}"
command -v "$readelf_bin" >/dev/null 2>&1 || {
  echo "assert_glibc_2_17: readelf not found: $readelf_bin" >&2
  exit 1
}
info="$(mktemp)"
trap 'rm -f "$info"' EXIT

"$readelf_bin" -W --version-info "$so" > "$info"
python3 - "$so" "$info" <<'PY'
import pathlib
import re
import sys

so, info = sys.argv[1], sys.argv[2]
text = pathlib.Path(info).read_text()
versions = sorted(set(re.findall(r"GLIBC_([0-9]+(?:\.[0-9]+)*)", text)))


def key(version: str) -> list[int]:
    return [int(part) for part in version.split(".")]


bad = [version for version in versions if key(version) > [2, 17]]
assert not bad, f"{so} requires glibc symbols newer than 2.17: {bad}"
print(
    f"glibc symbol ceiling ok for {so}: "
    + (f"GLIBC_{versions[-1]}" if versions else "no glibc symbols")
)
PY
