"""Paired SWA routing test. Every held-out prompt has its own randomized table."""

import argparse
import json
import random
import tempfile
from pathlib import Path

from benchmark import ask
from build import digest
from check_lookup import grade
from check_passes import prompt
from runtime import server

LENGTHS = (128, 182, 255, 256, 257, 322, 462, 512)


def lookup(length, trial, ascending=False):
    count, rem = divmod(length - 42, 7)
    extra = {
        0: "",
        2: " Check.",
        3: " Check twice.",
        4: " Check each row.",
        5: " Check each row carefully.",
    }
    start = prompt(256).splitlines()[0].removesuffix(" Check each row.")
    if rem == 1:
        start = start.replace("this table", "this table carefully")
    else:
        start += extra[rem]
    rng = random.Random(731071 + 100 * length + trial)
    vals = rng.sample(range(1000, 10000), count)
    index = rng.randrange(count)
    if ascending:
        step = rng.randint(11, 87)
        base = rng.randint(1000, 9999 - step * (count - 1))
        vals = [base + i * step for i in range(count)]
    body = "".join(f"K{i:03} = {v}\n" for i, v in enumerate(vals))
    return start + "\n" + body + f"Which value is assigned to K{index:03}?", str(
        vals[index]
    )


def run(runtime, out, ascending=False):
    with out.open("x", encoding="utf8") as f:
        for batch in (0, 1):
            cases = [(n, t) for n in LENGTHS for t in range(batch * 4, batch * 4 + 4)]
            random.Random(7021 + batch).shuffle(cases)
            for mode in ("npu", "auto") if batch == 0 else ("auto", "npu"):
                with server(runtime, "compatible", swa=mode) as (url, _, _):
                    ask(url, prompt(256))
                    for n, t in cases:
                        text, expected = lookup(n, t, ascending)
                        a = ask(url, text)
                        if a["tokens"] != n:
                            raise ValueError((n, a["tokens"]))
                        row = {
                            "swa": mode,
                            "trial": t,
                            "expected": expected,
                            **a,
                            **grade(a["answer"], expected),
                        }
                        print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                    print(mode, batch, flush=True)


def check_routes(runtime, out):
    with out.open("x", encoding="utf8") as f:
        for n in (256, 512, 513, 1582):
            case = prompt(n) if n == 256 else lookup(n, 0)[0]
            routes = {}
            for mode in ("npu", "cpu", "auto"):
                with tempfile.TemporaryDirectory() as temp:
                    trace = Path(temp)
                    with server(runtime, "compatible", swa=mode, trace_dir=trace) as (
                        url,
                        _,
                        _,
                    ):
                        result = ask(url, case)
                        if result["tokens"] != n:
                            raise ValueError((n, result["tokens"]))
                        answers = {str(n): result["answer"]}
                        if n == 256:
                            for other in (255, 257, 2049):
                                a = ask(url, prompt(other))
                                if a["tokens"] != other:
                                    raise ValueError(other)
                                answers[str(other)] = a["answer"]
                    hashes = []
                    for j in range(24):
                        layer = trace / f"layer{j}.bf16"
                        if layer.stat().st_size != 4096 * n:
                            raise ValueError(layer)
                        hashes.append(digest(layer))
                routes[mode] = hashes
                print(
                    json.dumps(
                        {"swa": mode, "tokens": n, "answers": answers, "sha256": hashes}
                    ),
                    file=f,
                    flush=True,
                )
                print(mode, n, answers, flush=True)
            if (
                routes["auto"] != routes["cpu" if n <= 512 else "npu"]
                or routes["cpu"] == routes["npu"]
            ):
                raise ValueError(f"Unexpected SWA routing at {n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--ascending",
        action="store_true",
        help="Use increasing values with random starts and steps",
    )
    group.add_argument(
        "--routes",
        action="store_true",
        help="Compare layer hashes at routing boundaries",
    )
    args = parser.parse_args()
    if args.routes:
        check_routes(args.runtime, args.output)
    else:
        run(args.runtime, args.output, args.ascending)
