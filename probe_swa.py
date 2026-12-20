"""Collect same-input sliding attention outputs from a diagnostic build only."""

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch

from benchmark import ask
from check_passes import prompt
from runtime import server


def bf16(x):
    return x.bfloat16().float()


def relative(actual, reference):
    return round(float((actual - reference).norm() / reference.norm()), 7)


def probe(folder, n, layer):
    def read(tag, heads=16, width=128):
        path = folder / f"swa{layer}{tag}"
        count = n * heads * width
        if path.stat().st_size != count * 2:
            raise ValueError(f"Unexpected tensor size for {path}")
        data = torch.from_file(str(path), dtype=torch.bfloat16, size=count)
        return (
            data.reshape(n, heads, width)
            .transpose(0, 1)
            .float()
            .repeat_interleave(16 // heads, dim=0)
        )

    q, k, v, g = read("q"), read("k", 4), read("v", 4), read("g", 16, 1)
    cpu, npu = read("cpu"), read("npu")
    pos = torch.arange(n)
    distance = pos[:, None] - pos[None, :]
    logits = (q @ k.transpose(-1, -2)) / math.sqrt(128)
    probs = logits.masked_fill((distance < 0) | (distance >= 256), -torch.inf).softmax(
        -1
    )
    ref = bf16(bf16(bf16(probs) @ v) * g)
    return {
        "n": n,
        "layer": layer,
        "cpu": relative(cpu, ref),
        "npu": relative(npu, ref),
        "npu_first": relative(npu[:, 0], ref[:, 0]),
        "npu_last": relative(npu[:, -1], ref[:, -1]),
    }


def collect(runtime, output):
    if b"Short SWA dump" not in (runtime / "lfm3_npu.dll").read_bytes():
        raise ValueError("Build the diagnostic runtime with accuracy/swa_probe.patch")
    torch.set_num_threads(6)
    rows = []
    for n in (129, 256, 257):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with server(runtime, "compatible", trace_dir=folder) as (url, _, _):
                if ask(url, prompt(n))["tokens"] != n:
                    raise ValueError("Unexpected token count")
            rows.extend(probe(folder, n, j) for j in (4, 8, 12, 16, 20))
    with output.open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.runtime, args.output)
