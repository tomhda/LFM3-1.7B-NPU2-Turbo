"""Check weight reuse across the 2,048-token NPU prefill pass boundary."""

import argparse
import json
from pathlib import Path

from benchmark import ask
from runtime import PROFILES, server

EXTRAS = {
    2047: " Check twice.",
    2048: " Check each row.",
    2049: " Check each row carefully.",
    3072: " Check every single row carefully.",
}


def prompt(length):
    header = (
        "Read this table and find the value for the requested key. "
        "Reply with only the four digits, without commentary."
    )
    rows = (length - 42) // 7
    table = "".join(f"K{i:03} = {1207 + 31 * i:04}\n" for i in range(rows))
    return header + EXTRAS[length] + "\n" + table + "Which value is assigned to K194?"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    for option in ("stock", "custom", "output"):
        a.add_argument(option, type=Path)
    args = a.parse_args()
    reference = {}
    mismatches = []
    with args.output.open("x", encoding="utf8") as f:
        for profile in PROFILES:
            folder = args.stock if profile == "stock" else args.custom
            with server(folder, profile) as (url, _, _):
                for length in EXTRAS:
                    result = ask(url, prompt(length))
                    if result["tokens"] != length:
                        raise ValueError(
                            f"Expected {length} tokens, got {result['tokens']}"
                        )
                    answer = result["answer"]
                    if profile == "stock":
                        reference[length] = answer
                    if not answer or reference[length] != answer:
                        mismatches.append((profile, length))
                    print(
                        json.dumps(
                            {"profile": profile, "tokens": length, "answer": answer}
                        ),
                        file=f,
                        flush=True,
                    )
                    print(profile, length, repr(answer[:60]), flush=True)
    if mismatches:
        raise ValueError(f"Check the following answers {mismatches}")


if __name__ == "__main__":
    main()
