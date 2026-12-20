"""Check every residual layer on one cold prompt per server, without keeping tensors."""

import argparse
import json
import tempfile
from pathlib import Path

from benchmark import ask
from build import digest
from runtime import server


def capture(folder, profile, prompt):
    with tempfile.TemporaryDirectory() as temp:
        trace = Path(temp)
        with server(folder, profile, trace_dir=trace) as (url, _, _):
            answer = ask(url, prompt)
        hashes = []
        for i in range(24):
            path = trace / f"layer{i}.bf16"
            if path.stat().st_size != 4096 * answer["tokens"]:
                raise ValueError(f"Invalid tensor size at layer {i}")
            hashes.append(digest(path))
        return {
            "tokens": answer["tokens"],
            "answer": answer["answer"],
            "sha256": hashes,
        }


def switched(folder, profile, threshold, cases):
    with server(folder, profile, prefill_min=threshold) as (url, _, _):
        return {key: ask(url, prompt)["answer"] for key, prompt in cases.items()}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stock", type=Path)
    a.add_argument("custom", type=Path)
    a.add_argument("output", type=Path)
    args = a.parse_args()
    questions = json.loads(
        Path(__file__).with_name("cases.json").read_text(encoding="utf8")
    )
    keys = ("python-12", "python-15", "schedule-39")
    cases = {q["id"]: q["prompt"] for q in questions if q["id"] in keys}
    with args.output.open("x", encoding="utf8") as f:
        stock48 = switched(args.stock, "stock", 48, cases)
        compact48 = switched(args.custom, "compact", 48, cases)
        compact128 = switched(args.custom, "compact", 128, cases)
        for key in keys:
            stock = capture(args.stock, "stock", cases[key])
            custom = capture(args.custom, "compatible", cases[key])
            differences = [
                i for i in range(24) if stock["sha256"][i] != custom["sha256"][i]
            ]
            print(
                json.dumps(
                    {
                        "id": key,
                        "stock": stock,
                        "compatible": custom,
                        "stock48": stock48[key],
                        "compact48": compact48[key],
                        "compact128": compact128[key],
                    }
                ),
                file=f,
                flush=True,
            )
            print(key, stock["tokens"], "different layers", differences, flush=True)
            if (
                stock48[key] != compact48[key]
                or compact128[key] != stock["answer"]
                or stock48[key] == stock["answer"]
            ):
                raise ValueError("Threshold check failed for " + key)
            if differences or stock != custom:
                raise ValueError("Compatibility check failed for " + key)


if __name__ == "__main__":
    main()
