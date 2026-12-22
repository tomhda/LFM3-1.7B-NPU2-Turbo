"""Small paired FastFlowLM 1.0.17 benchmark. Run on AC with both models installed."""

import argparse
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path

from build import EXE_HASH, digest
from runtime import DSPARK, MODEL, client, psutil, server

IDS = {
    "short-1",
    "short-2",
    "short-4",
    "short-7",
    "python-9",
    "shipping-17",
    "invoice-18",
    "category-20",
    "table-49",
    "table-51",
    "table-54",
    "table-56",
}
GENERATE = {
    "count": "Write the numbers from 1 to 50, separated by commas.",
    "code": "Write a Python function that merges two sorted lists using two pointers. Include examples. Output code only.",
    "mail": "取引先への納期変更のお詫びメールを件名から署名まで書いてください。部材の遅延により納期が4月5日から4月12日になり、代替品を4月3日に先行発送できます。",
}


def request(url, model, prompt, limit):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": limit,
        "temperature": 0,
        "top_k": 1,
        "seed": 1234,
        "repeat_penalty": 1.0,
        "think": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = finish = None
    text = ""
    usage = {}
    with client.open(req, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if event.get("error") or event.get("model", model) != model:
                raise RuntimeError("Unexpected completion for " + model)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                chunk = delta.get("content") or ""
                if chunk and first is None:
                    first = (time.perf_counter() - start) * 1000
                text += chunk
                finish = choice.get("finish_reason") or finish
    elapsed = (time.perf_counter() - start) * 1000
    if not finish or usage["prompt_tokens_details"]["cached_tokens"]:
        raise RuntimeError("Incomplete or cached response")
    return {
        "answer": text,
        "finish": finish,
        "ttft_ms": first,
        "elapsed_ms": elapsed,
        "tokens": usage["prompt_tokens"],
        "generated": usage["completion_tokens"],
        "prefill_ms": 1000 * usage["prefill_duration_ttft"],
        "decode_ms": 1000 * usage["decoding_duration"],
    }


def run(args):
    root = Path(os.environ.get("FLM_MODEL_PATH", Path.home() / ".flm")).resolve()
    os.environ["FLM_MODEL_PATH"] = str(root)
    hashes = {
        key: digest(root / "models" / name / file)
        for key, name, file in [
            ("target", "LFM3-1.7B-NPU2", "model.q4nx"),
            ("draft", "LFM3-1.7B-DSpark-NPU2", "dspark_weight.q4nx"),
        ]
    }
    tests = [
        q
        for q in json.loads(Path(__file__).with_name("cases.json").read_bytes())
        if q["id"] in IDS
    ]
    tests.extend({"id": k, "prompt": v} for k, v in GENERATE.items())
    order = [(p, d) for p in ("stock", "turbo") for d in (False, True)]
    for directory in (args.stock, args.turbo):
        if digest(directory / "flm.exe") != EXE_HASH:
            raise ValueError("Use v1.0.17 for both paths")
    with args.output.open("x", encoding="utf8") as out:
        for rep, sequence in enumerate((order, order[::-1])):
            for profile, draft in sequence:
                battery = psutil.sensors_battery()
                if battery and not battery.power_plugged:
                    raise RuntimeError("Connect AC power")
                directory = args.stock if profile == "stock" else args.turbo
                model = DSPARK if draft else MODEL
                with tempfile.TemporaryFile() as log:
                    with server(directory, profile, dspark=draft, log=log) as (
                        url,
                        proc,
                        load,
                    ):
                        request(
                            url, model, "Data: " + "x " * 145 + "Reply with OK.", 48
                        )
                        rows = []
                        for q in tests if not rep else tests[::-1]:
                            row = request(
                                url, model, q["prompt"], 48 if "expected" in q else 96
                            )
                            if "expected" in q:
                                row["correct"] = row["answer"].strip() == q["expected"]
                            rows.append(dict(id=q["id"], **row))
                        mem = proc.memory_info()
                    log.seek(0)
                    info = log.read()
                    for marker in (
                        b"NPU draft projections",
                        b"8-row NPU verify overlay",
                    ):
                        if (marker in info) != draft:
                            raise RuntimeError("Check DSpark activation")
                result = dict(
                    profile=profile,
                    model=model,
                    rep=rep,
                    load=load,
                    **hashes,
                    private_gib=mem.private / 2**30,
                    rss_gib=mem.rss / 2**30,
                    rows=rows,
                )
                print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
                print(
                    rep,
                    profile,
                    model,
                    sum(r.get("correct", False) for r in rows),
                    round(result["private_gib"], 2),
                    round(sum(r["elapsed_ms"] for r in rows)),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "turbo", "output"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
