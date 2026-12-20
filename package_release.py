"""Package the three release builds with the launcher and upstream notices."""

import argparse
import zipfile
from pathlib import Path

from build import MM, ROOT, digest
from install import PAYLOAD

FILES = (
    "build.py",
    "install.py",
    "runtime.py",
    "requirements.txt",
    "UPSTREAM-LICENSE.txt",
    "NOTICES.md",
    "THIRD_PARTY_NOTICES.txt",
    "LICENSE_BINARY.txt",
    "START.md",
)


def package(runtime, output):
    content = {name: ROOT / name for name in FILES}
    for name, sha in PAYLOAD.items():
        path = runtime / (MM if name == "mm.xclbin" else name)
        if digest(path) != sha:
            raise ValueError(f"Unexpected release build of {name}")
        content["payload/" + name] = path
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, path in content.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o644 << 16
            z.writestr(
                info,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    print(digest(output), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.runtime, args.output)
