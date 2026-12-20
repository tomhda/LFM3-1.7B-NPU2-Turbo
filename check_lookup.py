"""Compare the two sliding attention paths over all 30 keys in two tables."""

import argparse
import json
import re
from pathlib import Path

from benchmark import ask
from check_passes import prompt
from runtime import server


def query(i, variant):
    text = prompt(256)
    header, *rows, _ = text.splitlines()
    if variant == 1:
        rows = [f"K{k:03} = {4011 + 47 * ((17 * k + 7) % 30)}" for k in range(30)]
    assert len(rows) == 30
    return "\n".join([header, *rows, f"Which value is assigned to K{i:03}?"]), rows[
        i
    ].split(" = ")[1]


def grade(answer, expected):
    values = set(re.findall(r"(?<!\d)\d{4}(?!\d)", answer))
    return {"exact": answer.strip() == expected, "value": values == {expected}}


def run(runtime, output):
    modes = ("mm+attn", "mm+attn+swa")
    with output.open("x", encoding="utf8") as out:
        for variant in (0, 1):
            for mode in modes if variant == 0 else modes[::-1]:
                entries = []
                with server(runtime, "compatible", prefill_mode=mode) as (url, _, _):
                    for i in range(30) if variant == 0 else reversed(range(30)):
                        text, expected = query(i, variant)
                        answer = ask(url, text)
                        if answer["tokens"] != 256:
                            raise ValueError(f"Unexpected input length at {i}")
                        value = answer["answer"]
                        data = {
                            "mode": mode,
                            "variant": variant,
                            "key": i,
                            "expected": expected,
                            "answer": value,
                            **grade(value, expected),
                        }
                        entries.append(data)
                        print(
                            json.dumps(data, ensure_ascii=False), file=out, flush=True
                        )
                print(
                    variant,
                    mode,
                    sum(d["exact"] for d in entries),
                    sum(d["value"] for d in entries),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.runtime, args.output)
