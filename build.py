"""Prepare pinned sources, build the two Windows DLLs, or stage a separate runtime."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REV = "4bbd15c1e91b1e10bfaa334910257af880f62cb3"
ENGINE = Path("flm-dev-kit/FLM_DLL")
KERNEL = Path("flm-dev-kit/FLM_Xclbin/MM/host7_mt_variant_bias")
MM = Path("xclbins/LFM3-1.7B-NPU2/mm.xclbin")
EXE_HASH = "d97ec085f8fb1bcc7ec05dbbb8d15626d14b6683be88f1320d7622aaf51055b4"


def run(*cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def prepare(source, work):
    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args])

    if git("rev-parse", "HEAD").decode().strip() != REV:
        raise ValueError("Use the exact v1.0.16 source revision")
    paths = [
        ENGINE / "include",
        ENGINE / "cmake",
        ENGINE / "detail/gemm",
        ENGINE / "detail/lfm3_npu",
        ENGINE / "detail/q4nx",
        KERNEL,
    ]
    # Export tracked files at the tag, ignoring local changes and build artifacts.
    if work.exists():
        raise FileExistsError("Use a fresh build directory")
    work.mkdir(parents=True, exist_ok=False)
    names = []
    for sub in paths:
        files = (
            git("ls-tree", "-r", "--name-only", REV, "--", sub.as_posix())
            .decode()
            .splitlines()
        )
        if not files:
            raise ValueError(str(sub))
        names.extend(files)
    from io import BytesIO

    blob = BytesIO(
        subprocess.check_output(
            ["git", "-C", source, "cat-file", "--batch"],
            input="".join(REV + ":" + name + "\n" for name in names).encode(),
        )
    )
    for name in names:
        _, kind, size = blob.readline().split()
        if kind != b"blob":
            raise ValueError(name)
        out = work / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob.read(int(size)))
        if blob.read(1) != b"\n":
            raise ValueError("bad Git object framing")
    run("git", "apply", "--check", ROOT / "turbo.patch", cwd=work)
    run("git", "apply", ROOT / "turbo.patch", cwd=work)
    for name in ["aiebu_static", "q4_npu_eXpress", "dequant", "mha"]:
        out = (
            work
            / ("src/lib/xrt" if name == "aiebu_static" else ENGINE / "build/lib")
            / (name + ".lib")
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(git("show", REV + ":src/lib/xrt/" + name + ".lib"))


def build(work, cmake, xrt, lib):
    if not (xrt / "xrt/xrt_bo.h").is_file() or not (lib / "xrt_coreutil.lib").is_file():
        raise ValueError("Pass the XRT include and import library directories")
    for name in ["gemm", "lfm3_npu"]:
        folder = work / ("build-" + name)
        run(
            cmake,
            "-S",
            work / ENGINE / "detail" / name,
            "-B",
            folder,
            "-G",
            "Visual Studio 17 2022",
            "-A",
            "x64",
            "-DXRT_INCLUDE_DIR=" + str(xrt.resolve()),
            "-DXRT_LIB_DIR=" + str(lib.resolve()),
            "-DFLM_BOOST_INCLUDE_DIR=" + str(xrt.resolve()),
            "-DCMAKE_CXX_FLAGS=/Zc:__cplusplus /EHsc /utf-8 /MP3",
        )
        run(cmake, "--build", folder, "--config", "Release")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage(stock, lib, kernel, dest):
    if digest(stock / "flm.exe") != EXE_HASH:
        raise ValueError("Unexpected FastFlowLM executable")
    for dll in ("gemm.dll", "lfm3_npu.dll"):
        if digest(stock / dll) == digest(lib / dll):
            raise ValueError("Expected rebuilt " + dll)
    if digest(stock / MM) == digest(kernel):
        raise ValueError("Expected a 128-row kernel")
    dest.mkdir(parents=True, exist_ok=False)
    for p in stock.iterdir():
        if (
            p.is_file()
            and p.suffix.lower() in (".exe", ".dll", ".json")
            and p.name not in ["gemm.dll", "lfm3_npu.dll"]
        ):
            shutil.copy2(p, dest / p.name)
    for name in (
        "LICENSE_RUNTIME.txt",
        "LICENSE_BINARY.txt",
        "THIRD_PARTY_NOTICES.txt",
    ):
        shutil.copy2(stock / name, dest / name)
    shutil.copytree((stock / MM).parent, (dest / MM).parent)
    shutil.copy2(kernel, dest / MM)
    for dll in ("gemm.dll", "lfm3_npu.dll"):
        shutil.copy2(lib / dll, dest / dll)
    (dest / "turbo.sha256").write_text(
        "".join(
            digest(dest / p) + "  " + str(p) + "\n"
            for p in ["flm.exe", "gemm.dll", "lfm3_npu.dll", MM]
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("source", type=Path)
    b = sub.add_parser("build")
    b.add_argument("include", type=Path)
    b.add_argument("lib", type=Path)
    b.add_argument("--cmake", default="cmake")
    c = sub.add_parser("stage")
    c.add_argument("stock", type=Path)
    c.add_argument("--output", type=Path, default=ROOT / "runtime")
    args = p.parse_args()
    work = ROOT / "build"
    if args.action == "prepare":
        prepare(args.source, work)
    if args.action == "build":
        build(work, args.cmake, args.include, args.lib)
    if args.action == "stage":
        stage(
            args.stock, work / ENGINE / "build/lib", work / "mm128.xclbin", args.output
        )
