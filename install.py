"""Assemble an isolated Turbo runtime from a verified FastFlowLM Windows ZIP."""

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from build import MM, ROOT, digest, stage

STOCK_URL = "https://github.com/ROCm/FastFlowLM/releases/download/v1.0.16/fastflowlm_1.0.16_windows_amd64.zip"
STOCK_HASH = "a0cdc96e75818cf73d3f38cf05133b949d37ddf665cd5a0378b2ae51872a6338"
PAYLOAD = {
    "gemm.dll": "1046ce6c0d9b8f357e271a12ee73ce0da6bf4cc61126c6e3df1a385ca95ec5fc",
    "lfm3_npu.dll": "0dc9e05dc2a0687536f847677140e2edbb23137beeea955269260f7d0c89e3df",
    "mm.xclbin": "fd636c809a628c6d305121bcfafc9397c49626fa4e5e7f18a33baa60da39147d",
}


def verify(folder):
    for name, expected in PAYLOAD.items():
        if not (folder / name).is_file() or digest(folder / name) != expected:
            raise ValueError(
                f"Missing or damaged {name}. Extract the Windows ZIP from Releases."
            )


def install(root, archive=None):
    dest = root / "runtime"
    if dest.exists():
        raise FileExistsError(
            "runtime already exists. Extract Turbo into a fresh folder."
        )
    payload = root / "payload"
    verify(payload)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        if archive is None:
            print(
                "Downloading the official FastFlowLM 1.0.16 Windows ZIP (53 MB)...",
                flush=True,
            )
            archive = work / "stock.zip"
            with (
                urllib.request.urlopen(STOCK_URL, timeout=90) as response,
                archive.open("xb") as out,
            ):
                shutil.copyfileobj(response, out, length=1024 * 1024)
        if digest(archive) != STOCK_HASH:
            raise ValueError(
                "Expected the original FastFlowLM v1.0.16 Windows AMD64 ZIP. SHA-256 mismatch."
            )
        stock = work / "stock"
        with zipfile.ZipFile(archive) as package:
            package.extractall(stock)
        ready = work / "ready"
        stage(stock, payload, payload / "mm.xclbin", ready)
        for name, expected in PAYLOAD.items():
            if digest(ready / (MM if name == "mm.xclbin" else name)) != expected:
                raise ValueError(f"Staging failed for {name}")
        ready.rename(dest)
    print("Ready. Run .\\runtime\\flm.exe pull lfm3:1.7b if you need the model.")
    print("Start with python runtime.py runtime --profile turbo")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stock-zip", type=Path, help="Use a local copy of the original Windows ZIP"
    )
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize < 2**32:
        parser.error("Use 64-bit Python on Windows.")
    try:
        install(ROOT, args.stock_zip)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Installation failed. {exc}\n")
