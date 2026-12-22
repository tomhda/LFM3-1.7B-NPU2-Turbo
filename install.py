"""Assemble an isolated Turbo runtime from a verified FastFlowLM Windows ZIP."""

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from build import MM, ROOT, digest, stage

STOCK_URL = "https://github.com/ROCm/FastFlowLM/releases/download/v1.0.17/fastflowlm_1.0.17_windows_amd64.zip"
STOCK_HASH = "1cfa27b8663189ec5f3e51fef097b007dc8401fed9a3e6db4c1a86eb9b6f7ec5"
PAYLOAD = {
    "gemm.dll": "a9e054fb2042d31c7637425368f3a68e984831441650fdb8bb3297770760010c",
    "lfm3_npu.dll": "e00aafc27e206564756680e8062e866f5e0e6fe275ef70ad03471aa85e0fc8fd",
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
                "Downloading the official FastFlowLM 1.0.17 Windows ZIP (68 MB)...",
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
                "Expected the original FastFlowLM v1.0.17 Windows AMD64 ZIP. SHA-256 mismatch."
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
