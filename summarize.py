import argparse
import json
from pathlib import Path
from statistics import median


def summarize(path, *, long_only=False):
    runs = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    policies = {r.get("swa", "npu") for r in runs}
    if len(policies) > 1:
        raise ValueError("Summarize each sliding attention policy separately")
    cases = json.loads(
        Path(__file__).with_name("cases.json").read_text(encoding="utf8")
    )
    if long_only:
        cases = [q for q in cases if q["id"].startswith("table-")]
    correct = {q["id"]: q["expected"] for q in cases}
    result = {}
    reference = {}
    for mode in ["stock", "previous", "compatible", "compact", "balanced", "turbo"]:
        subset = [g for g in runs if g["profile"] == mode]
        if not subset:
            continue
        scores = {}
        for group in subset:
            assert sorted(x["id"] for x in group["rows"]) == sorted(correct)
            for a in group["rows"]:
                assert a["correct"] == (a["answer"].strip() == correct[a["id"]])
                scores.setdefault(a["id"], set()).add(a["answer"])
        if mode == "stock":
            reference = scores
        groups = {
            "all": lambda a: True,
            "under48": lambda a: a["tokens"] < 48,
            "48to127": lambda a: 48 <= a["tokens"] <= 127,
            "128plus": lambda a: a["tokens"] >= 128,
        }
        summary = {}
        for name, keep in groups.items():
            batch = [a for g in subset for a in g["rows"] if keep(a)]
            visible = [a["ttft_ms"] for a in batch if a["ttft_ms"] is not None]
            summary[name] = {
                "unique": len({a["id"] for a in batch}),
                "count": len(batch),
                "exact": sum(a["correct"] for a in batch),
                "visible": len(visible),
                "ttft_ms": round(median(visible), 1) if visible else None,
                "end_ms": round(median(a["elapsed_ms"] for a in batch), 1)
                if batch
                else None,
            }
        result[mode] = {
            "private_gib": round(median(g["private_gib"] for g in subset), 3),
            "system_delta_gib": round(median(g["system_delta_gib"] for g in subset), 3),
            "by_length": summary,
            "unstable": sorted(k for k, v in scores.items() if len(v) > 1),
            "different_vs_stock": sorted(
                k for k, v in scores.items() if k in reference and v != reference[k]
            ),
        }
        if any("swa" in row for row in subset):
            result[mode]["swa"] = subset[0].get("swa", "npu")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--long-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.results, long_only=args.long_only), indent=2))
