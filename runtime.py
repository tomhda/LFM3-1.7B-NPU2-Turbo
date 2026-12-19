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
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
smi = Path(os.environ["SystemRoot"]) / "System32/AMD/xrt-smi.exe"
PROFILES = ("stock", "compatible", "compact", "turbo")


def power():
    result = subprocess.check_output(
        [smi, "examine", "--report", "platform"], text=True, errors="replace"
    )
    for line in result.splitlines():
        if line.strip().startswith("Power Mode") and ":" in line:
            return line.split(":", 1)[1].strip().lower()
    raise RuntimeError("Cannot read NPU power mode")


@contextlib.contextmanager
def server(directory, profile, port=0):
    if profile not in PROFILES:
        raise ValueError(profile)
    folder = directory.resolve()
    exe = folder / "flm.exe"

    if digest(exe) != EXE_HASH:
        raise ValueError("Expected FastFlowLM Windows v1.0.16")
    manifest = folder / "turbo.sha256"
    if profile != "stock":
        expected = {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in manifest.read_text().splitlines()
        }
        for name in ("flm.exe", "lfm3_npu.dll", "gemm.dll", str(MM)):
            if expected.get(name) != digest(folder / name):
                raise ValueError("Mismatched build: " + name)
    elif manifest.exists():
        raise ValueError("Use an original FastFlowLM distribution with stock")
    before = power()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LFM3_", "FLM_DSPARK_")) and k != "FLM_PREFILL_THREADS"
    }
    if profile != "stock":
        env.update(
            LFM3_KEEP_WEIGHTS="1" if profile == "turbo" else "0",
            LFM3_SEQ_OVERLAP="1",
            LFM3_PREFILL_MIN="128" if profile == "compatible" else "48",
            FLM_PREFILL_THREADS="4",
        )
        if profile == "turbo" and psutil.virtual_memory().available < 7 * 2**30:
            raise RuntimeError("Less than 7 GiB available. Use compact.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        port = sock.getsockname()[1]
    url = "http://127.0.0.1:" + str(port)
    cmd = [
        exe,
        "serve",
        MODEL,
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
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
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
    a.add_argument("--profile", choices=PROFILES, default="compact")
    a.add_argument("--port", type=int, default=8341)
    args = a.parse_args()
    try:
        with server(args.directory, args.profile, args.port) as (url, p, load):
            print(url + "/v1", MODEL, flush=True)
            while p.is_running():
                time.sleep(1)
    except KeyboardInterrupt:
        pass
