"""Ablate the FastFlowLM prefill stages on three neighboring input lengths."""

import argparse
import json
import tempfile
from pathlib import Path

from benchmark import ask
from build import digest
from check_passes import prompt
from runtime import server


def run(folder, output):
    modes = ("host", "mm", "mm+attn", "mm+attn+swa")
    with output.open("x", encoding="utf8") as out:
        for i, mode in enumerate(modes + modes[::-1]):
            with tempfile.TemporaryDirectory() as temp:
                trace = Path(temp)
                with server(
                    folder, "compatible", trace_dir=trace, prefill_mode=mode
                ) as (url, _, _):
                    results = {}
                    for n in (256, 255, 257) if i < 4 else (256, 257, 255):
                        a = ask(url, prompt(n))
                        if a["tokens"] != n:
                            raise ValueError("Wrong input length")
                        results[str(n)] = a["answer"]
                hashes = []
                for j in range(24):
                    layer = trace / f"layer{j}.bf16"
                    if layer.stat().st_size != 256 * 4096:
                        raise ValueError("Unexpected residual size")
                    hashes.append(digest(layer))
                if (trace / "embed.bf16").exists() != (mode == "host"):
                    raise ValueError("Unexpected prefill path")
                print(
                    json.dumps(
                        {"mode": mode, "answers": results, "sha256_256": hashes}
                    ),
                    file=out,
                    flush=True,
                )
                print(mode, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runtime", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.runtime, args.output)
