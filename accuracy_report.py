"""Pair CPU references with the checked-in Compatible responses. No inference required."""

import json
from collections import Counter
from pathlib import Path

from check_lookup import grade, query
from check_passes import EXTRAS

BASE = Path(__file__).resolve().parent
DATA = BASE / "accuracy"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def keyed(records):
    result = {r["id"]: r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate prompt")
    return result


def couple(a, b, ids):
    pairs = Counter((a[k]["correct"], b[k]["correct"]) for k in ids)
    return {
        "both": pairs[True, True],
        "only_left": pairs[True, False],
        "only_right": pairs[False, True],
        "neither": pairs[False, False],
        "changed_grade": [k for k in ids if a[k]["correct"] != b[k]["correct"]],
    }


def lookup_report(path):
    records = rows(path)
    modes = ("mm+attn", "mm+attn+swa")
    index = {(r["mode"], r["variant"], r["key"]): r for r in records}
    if len(index) != 120 or len(records) != 120:
        raise ValueError("Expected 60 matched pairs")
    results = {}
    for variant in (0, 1):
        counts = Counter()
        for i in range(30):
            expected = query(i, variant)[1]
            pair = [
                grade(index[mode, variant, i]["answer"], expected) for mode in modes
            ]
            for metric in ("exact", "value"):
                counts[metric + "_host_swa"] += pair[0][metric]
                counts[metric + "_npu_swa"] += pair[1][metric]
                counts[metric + "_host_only"] += pair[0][metric] and not pair[1][metric]
                counts[metric + "_npu_only"] += pair[1][metric] and not pair[0][metric]
        results[str(variant)] = dict(counts)
    return results


def report(data=DATA):
    questions = json.loads((BASE / "cases.json").read_text(encoding="utf8"))
    main = [q["id"] for q in questions]
    expected = {q["id"]: q["expected"] for q in questions}
    extra = {f"boundary-{n}": "1486" if n < 1000 else "7221" for n in EXTRAS}
    expected.update(extra)
    bf = keyed(rows(data / "bf16.jsonl"))
    q4 = keyed(rows(data / "unpacked.jsonl"))
    runs = [
        r["rows"] for r in rows(BASE / "results.jsonl") if r["profile"] == "compatible"
    ]
    if len(runs) != 2:
        raise ValueError("Need two Compatible passes")
    flm = keyed(runs[0])
    for r in runs[1]:
        if (r["answer"], r["tokens"]) != (
            flm[r["id"]]["answer"],
            flm[r["id"]]["tokens"],
        ):
            raise ValueError("Unstable Compatible run")
    for r in rows(BASE / "passes.jsonl"):
        if r["profile"] == "compatible":
            key = f"boundary-{r['tokens']}"
            flm[key] = {**r, "correct": r["answer"].strip() == expected[key]}
    methods = {"bf16": bf, "unpacked": q4, "compatible": flm}
    for method in methods.values():
        if set(method) != set(expected):
            raise ValueError("Prompt set mismatch")
        for k, answer in expected.items():
            if method[k]["correct"] != (method[k]["answer"].strip() == answer):
                raise ValueError("Score mismatch at " + k)
    for k in expected:
        if (
            bf[k]["input_sha256"] != q4[k]["input_sha256"]
            or len({m[k]["tokens"] for m in methods.values()}) != 1
        ):
            raise ValueError("Input mismatch at " + k)
    groups = {
        name: [k for k in main if k.split("-")[0] == name]
        for name in sorted({k.split("-")[0] for k in main})
    }
    groups.update(main=main, boundary=list(extra))
    counts = {
        k: {
            name: sum(method[i]["correct"] for i in ids)
            for name, method in methods.items()
        }
        for k, ids in groups.items()
    }
    return {
        "strict": counts,
        "lookup": lookup_report(data / "lookup.jsonl"),
        "main_pairs": {
            l + "_vs_" + r: couple(methods[l], methods[r], main)
            for l, r in [
                ("bf16", "unpacked"),
                ("unpacked", "compatible"),
                ("bf16", "compatible"),
            ]
        },
        "main_48_token_responses": {
            name: [k for k in main if m[k]["generated"] == 48]
            for name, m in methods.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
