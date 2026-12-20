import argparse
import json
import time
import urllib.request
from pathlib import Path

from build import digest
from runtime import MODEL, PROFILES, client, psutil, server


def ask(url, prompt):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 48,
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
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.perf_counter()
    first = None
    answer = ""
    usage = {}
    with client.open(req, timeout=90) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            data = json.loads(line[5:])
            usage = data.get("usage") or usage
            for c in data.get("choices", []):
                s = (c.get("delta") or {}).get("content")
                if s:
                    if first is None:
                        first = time.perf_counter() - t
                    answer += s
    if usage["prompt_tokens_details"]["cached_tokens"]:
        raise RuntimeError("unexpected cache hit")
    return {
        "tokens": usage["prompt_tokens"],
        "generated": usage["completion_tokens"],
        "answer": answer,
        "ttft_ms": None if first is None else round(first * 1000, 2),
        "elapsed_ms": round((time.perf_counter() - t) * 1000, 2),
    }


def run(args):
    tests = json.loads(
        Path(__file__).with_name("cases.json").read_text(encoding="utf-8-sig")
    )
    if args.long_only:
        tests = [q for q in tests if q["id"].startswith("table-")]
    assert len({q["prompt"] for q in tests}) == len(tests)
    order = args.order.split(",")
    for name in order:
        if name not in (*PROFILES, "previous"):
            raise ValueError(f"Unknown profile {name!r}")
    if args.swa != "npu" and ("previous" in order or "stock" in order):
        raise ValueError(
            "Choose only patched profiles with --order for this SWA policy"
        )
    if "previous" in order:
        if args.previous is None:
            raise ValueError("Pass --previous with the prior Compatible runtime")
        if digest(args.previous / "lfm3_npu.dll") == digest(
            args.custom / "lfm3_npu.dll"
        ):
            raise ValueError("Previous and current LFM3 DLLs are identical")
    seen = set()
    with args.output.open("x", encoding="utf8") as f:
        for profile in order:
            battery = psutil.sensors_battery()
            if battery and not battery.power_plugged:
                raise RuntimeError("Connect AC power")
            avail = psutil.virtual_memory().available
            folder = args.stock if profile == "stock" else args.custom
            launch_profile = profile
            if profile == "previous":
                folder = args.previous
                launch_profile = "compatible"
            with server(folder, launch_profile, swa=args.swa) as (
                url,
                p,
                load,
            ):
                warm = ask(url, "Data: " + "x " * 145 + "Reply with OK.")
                data = []
                for q in tests if profile not in seen else tests[::-1]:
                    a = ask(url, q["prompt"])
                    data.append(
                        dict(
                            id=q["id"],
                            correct=a["answer"].strip() == q["expected"],
                            **a,
                        )
                    )
                seen.add(profile)
                mi = p.memory_info()
                row = {
                    "profile": profile,
                    "swa": args.swa,
                    "load": load,
                    "warm": warm,
                    "system_delta_gib": (avail - psutil.virtual_memory().available)
                    / 2**30,
                    "rss_gib": mi.rss / 2**30,
                    "private_gib": mi.private / 2**30,
                    "rows": data,
                }
                print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                print(
                    profile,
                    round(row["system_delta_gib"], 2),
                    round(row["private_gib"], 2),
                    sum(x["correct"] for x in data),
                    flush=True,
                )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("stock", "custom", "output"):
        a.add_argument(name, type=Path)
    a.add_argument(
        "--long-only",
        action="store_true",
        help="Run the eight 182–1582 token table lookups",
    )
    a.add_argument(
        "--previous", type=Path, help="Staged runtime from 93a13b8 for comparison"
    )
    a.add_argument(
        "--order",
        default="stock,compatible,compact,balanced,turbo,turbo,balanced,compact,compatible,stock",
    )
    a.add_argument("--swa", choices=("npu", "cpu", "auto"), default="npu")
    run(a.parse_args())
