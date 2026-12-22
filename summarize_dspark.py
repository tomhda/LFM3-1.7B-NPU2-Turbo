"""Summarize the two reversed passes recorded by dspark.py."""

import json
import sys
from pathlib import Path
from statistics import median

from dspark import DSPARK, GENERATE, IDS, MODEL


def metrics(rows):
    def middle(name):
        values = [r[name] for r in rows if r[name] is not None]
        return round(median(values), 1) if values else None

    duration = sum(r["decode_ms"] for r in rows)
    return {
        "n": len(rows),
        "prefill_ms": middle("prefill_ms"),
        "first_ms": middle("ttft_ms"),
        "end_ms": middle("elapsed_ms"),
        "decode_tps": round(sum(r["generated"] for r in rows) * 1000 / duration, 1)
        if duration
        else None,
        "blank": sum(not r["answer"].strip() for r in rows),
        "capped": sum(r["finish"] == "length" for r in rows),
    }


def summarize(records):
    if len(records) != 8 or len({(r["target"], r["draft"]) for r in records}) != 1:
        raise ValueError("Expected eight passes on one target and drafter")
    result = {"target": records[0]["target"], "draft": records[0]["draft"]}
    ref = {}
    for profile in ("stock", "turbo"):
        for model in (MODEL, DSPARK):
            passes = [
                r for r in records if (r["profile"], r["model"]) == (profile, model)
            ]
            if sorted(r["rep"] for r in passes) != [0, 1]:
                raise ValueError("Missing or duplicated pass")
            data = {(p["rep"], r["id"]): r for p in passes for r in p["rows"]}
            if any(len(p["rows"]) != len(IDS) + len(GENERATE) for p in passes) or set(
                data
            ) != {(i, key) for i in range(2) for key in IDS.union(GENERATE)}:
                raise ValueError("Missing or duplicated prompt")
            if not ref:
                ref = data
            if model == MODEL:
                base = data
            if any(r["tokens"] != ref[k]["tokens"] for k, r in data.items()):
                raise ValueError("Input token count changed")
            short = [r for r in data.values() if r["id"] in IDS]
            full = [r for r in data.values() if r["id"] in GENERATE]
            name = profile + ("+dspark" if model == DSPARK else "")
            result[name] = dict(
                private_gib=round(median(p["private_gib"] for p in passes), 2),
                same_as_stock=sum(
                    r["answer"] == ref[k]["answer"] for k, r in data.items()
                ),
                changed_with_draft=[
                    key
                    for (i, key), r in data.items()
                    if r["answer"] != base[i, key]["answer"]
                ],
                unstable=sorted(
                    k
                    for k in IDS.union(GENERATE)
                    if data[0, k]["answer"] != data[1, k]["answer"]
                ),
                correct=sum(r["correct"] for r in short),
                short=metrics(short),
                small=metrics([r for r in short if r["tokens"] < 48]),
                medium=metrics([r for r in short if 48 <= r["tokens"] < 128]),
                long=metrics([r for r in short if r["tokens"] >= 128]),
                generation=metrics(full),
                **{k: metrics([r for r in full if r["id"] == k]) for k in GENERATE},
            )
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(
                list(map(json.loads, Path(sys.argv[1]).read_bytes().splitlines()))
            ),
            indent=2,
        )
    )
