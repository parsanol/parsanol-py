#!/usr/bin/env python3
"""Tag a built wheel as the compiled binding's ABI-3 platform wheel.

parsanol wheels carry the PyO3 extension (`parsanol/_native.abi3.so` /
`_native.pyd`, parsanol-py#177) beside the vendored engine cdylib, so
setuptools' `py3-none-any` tag is wrong twice over: the content is
platform-specific and its ABI is CPython's stable ABI from 3.9 on
(`cp39-abi3`). This script flips `Root-Is-Purelib` to false in the WHEEL
metadata and rewrites the tags (`wheel tags --remove`), which also
rebuilds RECORD. Arguments: <wheel> <python-tag> <abi-tag> <platform-tag>.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import zipfile


def flip_purelib(wheel: str) -> None:
    """Rewrite WHEEL's Root-Is-Purelib to false, preserving the archive."""
    directory = os.path.dirname(os.path.abspath(wheel))
    handle, temporary = tempfile.mkstemp(suffix=".whl", dir=directory)
    os.close(handle)
    try:
        with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(
            temporary, "w", zipfile.ZIP_DEFLATED
        ) as target:
            for item in source.infolist():
                data = source.read(item.filename)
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
                    data = replaced.encode("utf-8")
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
