import argparse
import contextlib
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil

from build import EXE_HASH, MM, digest

MODEL = "lfm3:1.7b"
DSPARK = "lfm3-dspark:1.7b"
# Keep v0.1.0 available for previously recorded LoRA runs.
LEGACY_EXE_HASH = "d97ec085f8fb1bcc7ec05dbbb8d15626d14b6683be88f1320d7622aaf51055b4"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
smi = Path(os.environ["SystemRoot"]) / "System32/AMD/xrt-smi.exe"
RESIDENT = {"compatible": 0, "compact": 0, "balanced": 8, "turbo": 24}
PROFILES = ("stock", *RESIDENT)


def profile_options(profile, logical_cpus):
    if profile == "stock":
        return {}
    compatible = profile == "compatible"
    return {
        "LFM3_RESIDENT_LAYERS": str(RESIDENT[profile]),
        "LFM3_KEEP_WEIGHTS": "1" if profile == "turbo" else "0",
        "LFM3_SEQ_OVERLAP": "1",
        "LFM3_PREFILL_MIN": "128" if compatible else "48",
        "FLM_PREFILL_THREADS": str(min(logical_cpus, 16)) if compatible else "4",
    }


def power():
    result = subprocess.check_output(
        [smi, "examine", "--report", "platform"], text=True, errors="replace"
    )
    for line in result.splitlines():
        if line.strip().startswith("Power Mode") and ":" in line:
            return line.split(":", 1)[1].strip().lower()
    raise RuntimeError("Cannot read NPU power mode")


@contextlib.contextmanager
def server(
    directory,
    profile,
    port=0,
    *,
    trace_dir=None,
    prefill_min=None,
    prefill_mode=None,
    swa="npu",
    dspark=False,
    log=subprocess.DEVNULL,
):
    if profile not in PROFILES:
        raise ValueError(profile)
    if swa not in ("npu", "cpu", "auto"):
        raise ValueError("Unknown sliding attention policy")
    if swa != "npu" and (profile == "stock" or prefill_mode is not None):
        raise ValueError(
            "SWA policy requires a modified runtime and no prefill override"
        )
    folder = directory.resolve()
    exe = folder / "flm.exe"

    version = digest(exe)
    if version not in (EXE_HASH, LEGACY_EXE_HASH):
        raise ValueError("Expected FastFlowLM Windows v1.0.17 or v1.0.16")
    if dspark and version != EXE_HASH:
        raise ValueError("Use the v1.0.17 runtime for DSpark")
    manifest = folder / "turbo.sha256"
    if profile != "stock":
        expected = {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in manifest.read_text().splitlines()
        }
        for name in ("flm.exe", "lfm3_npu.dll", "gemm.dll", str(MM)):
            if expected.get(name) != digest(folder / name):
                raise ValueError("Mismatched build: " + name)
        binary = (folder / "lfm3_npu.dll").read_bytes()
        if swa != "npu" and b"LFM3_SWA_POLICY" not in binary:
            raise ValueError("Rebuild the LFM3 patch for the requested SWA policy")
        if b"LFM3_RESIDENT_LAYERS" not in binary:
            raise ValueError(
                "Rebuild and stage the current LFM3 patch before launching"
            )
    elif manifest.exists():
        raise ValueError("Use an original FastFlowLM distribution with stock")
    before = power()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LFM3_", "FLM_DSPARK_")) and k != "FLM_PREFILL_THREADS"
    }
    if profile != "stock":
        env.update(profile_options(profile, os.cpu_count() or 1))
        env["LFM3_SWA_POLICY"] = swa
        if profile in ("turbo", "balanced"):
            minimum = 7 if profile == "turbo" else 5
            if psutil.virtual_memory().available < minimum * 2**30:
                raise RuntimeError(
                    f"Less than {minimum} GiB available. Use compatible."
                )
    # Experimental controls for layer and prefill diagnosis only.
    if prefill_mode is not None:
        if prefill_mode not in ("host", "mm", "mm+attn", "mm+attn+swa"):
            raise ValueError("Unexpected prefill stage")
        env["LFM3_PREFILL"] = prefill_mode
    if prefill_min is not None:
        if prefill_min not in (48, 128):
            raise ValueError("Unexpected prefill threshold")
        env["LFM3_PREFILL_MIN"] = str(prefill_min)
    if trace_dir is not None:
        if not trace_dir.is_dir() or any(trace_dir.iterdir()):
            raise ValueError("Expected a fresh, empty trace directory")
        env["LFM3_DUMP_DIR"] = str(trace_dir.resolve())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        port = sock.getsockname()[1]
    url = "http://127.0.0.1:" + str(port)
    cmd = [
        exe,
        "serve",
        DSPARK if dspark else MODEL,
        "--pmode",
        "performance",
        "--prefix-slots",
        "0",
        "-c",
        "4096",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    start = time.perf_counter()
    p = subprocess.Popen(
        cmd,
        env=env,
        cwd=folder,
        stdout=log,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        while time.perf_counter() - start < 90:
            if p.poll() is not None:
                raise RuntimeError(f"FLM startup failed ({p.returncode})")
            try:
                with client.open(url + "/v1/models", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("FLM startup timed out")
        load = time.perf_counter() - start
        if power() != "performance":
            raise RuntimeError("Unexpected power mode")
        yield url, psutil.Process(p.pid), load
    finally:
        if p.poll() is None:
            p.terminate()
        p.wait(timeout=15)
        if power() != before:
            subprocess.run(
                [smi, "configure", "--pmode", before],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            if power() != before:
                raise RuntimeError("NPU power mode was not restored")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("directory", type=Path)
    a.add_argument("--profile", choices=PROFILES, default="compatible")
    a.add_argument(
        "--swa",
        choices=("npu", "cpu", "auto"),
        default="npu",
        help="Sliding attention during NPU prefill. Auto uses host attention through 512 tokens.",
    )
    a.add_argument(
        "--dspark", action="store_true", help="Use the separate LFM3 DSpark draft model"
    )
    a.add_argument("--port", type=int, default=8341)
    args = a.parse_args()
    try:
        with server(
            args.directory, args.profile, args.port, swa=args.swa, dspark=args.dspark
        ) as (
            url,
            p,
            load,
        ):
            print(url + "/v1", DSPARK if args.dspark else MODEL, flush=True)
            while p.is_running():
                time.sleep(1)
    except KeyboardInterrupt:
        pass
