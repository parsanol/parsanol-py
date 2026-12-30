#!/usr/bin/env python3
"""Tag a built wheel as the compiled binding's ABI-3 platform wheel.

parsanol wheels carry the PyO3 extension (`parsanol/_native.abi3.so` /
`_native.pyd`, parsanol-py#177) beside the vendored engine cdylib, so
setuptools' `py3-none-any` tag is wrong twice over: the content is
platform-specific and its ABI is CPython's stable ABI from 3.9 on
(`cp39-abi3`). This script flips `Root-Is-Purelib` to false in the WHEEL
metadata, updates the WHEEL row in RECORD to match (or `wheel tags`
aborts on the stale hash), and rewrites the tags (`wheel tags --remove`),
which also rebuilds RECORD. Arguments: <wheel> <python-tag> <abi-tag>
<platform-tag>.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import re
import subprocess
import sys
import tempfile
import zipfile


def record_digest(data: bytes) -> str:
    """The RECORD hash form: `sha256=<urlsafe-base64, no padding>`."""
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return "sha256=" + encoded.rstrip(b"=").decode("ascii")


def flip_purelib(wheel: str) -> None:
    """Rewrite WHEEL's Root-Is-Purelib to false and refresh its RECORD
    row, preserving the archive's member order and metadata."""
    directory = os.path.dirname(os.path.abspath(wheel))
    handle, temporary = tempfile.mkstemp(suffix=".whl", dir=directory)
    os.close(handle)
    try:
        with zipfile.ZipFile(wheel) as source:
            members = [(item, source.read(item.filename)) for item in source.infolist()]
        wheel_name = None
        wheel_data = None
        for item, data in members:
            if item.filename.endswith(".dist-info/WHEEL"):
                text = data.decode("utf-8")
                replaced = re.sub(
                    r"(?m)^Root-Is-Purelib: true\s*$",
                    "Root-Is-Purelib: false",
                    text,
                )
                if replaced == text:
                    raise SystemExit(
                        f"expected 'Root-Is-Purelib: true' in {item.filename}"
                    )
                wheel_name = item.filename
                wheel_data = replaced.encode("utf-8")
        if wheel_name is None:
            raise SystemExit(f"no .dist-info/WHEEL member in {wheel}")
        record_name = wheel_name.rsplit("/", 1)[0] + "/RECORD"
        updated_record = False
        rewritten = []
        for item, data in members:
            if item.filename == wheel_name:
                data = wheel_data
            elif item.filename == record_name:
                text = data.decode("utf-8")
                rows = list(csv.reader(io.StringIO(text)))
                for row in rows:
                    if row and row[0] == wheel_name:
                        row[1:] = [record_digest(wheel_data), str(len(wheel_data))]
                        updated_record = True
                if not updated_record:
                    raise SystemExit(f"no RECORD row for {wheel_name} in {wheel}")
                buffer = io.StringIO()
                csv.writer(buffer, lineterminator="\n").writerows(rows)
                data = buffer.getvalue().encode("utf-8")
            rewritten.append((item, data))
        if not updated_record:
            raise SystemExit(f"no {record_name} member in {wheel}")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as target:
            for item, data in rewritten:
                target.writestr(item, data)
        os.replace(temporary, wheel)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(
            "usage: retag_wheel.py <wheel> <python-tag> <abi-tag> <platform-tag>",
            file=sys.stderr,
        )
        return 2
    wheel, python_tag, abi_tag, platform_tag = argv[1:5]
    flip_purelib(wheel)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "wheel",
            "tags",
            "--remove",
            "--python-tag",
            python_tag,
            "--abi-tag",
            abi_tag,
            "--platform-tag",
            platform_tag,
            wheel,
        ],
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
