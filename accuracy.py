"""Run LiquidAI LFM3-1.7B on the CPU with original or unpacked FastFlowLM weights."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from check_passes import EXTRAS, prompt

ROOT = Path(__file__).resolve().parent


def cases():
    suite = json.loads((ROOT / "cases.json").read_text(encoding="utf8"))
    for length in EXTRAS:
        suite.append(
            {
                "id": f"boundary-{length}",
                "prompt": prompt(length),
                "expected": "1486" if length < 1000 else "7221",
            }
        )
    return suite


def encode(tok, q):
    text = tok.apply_chat_template(
        [{"role": "user", "content": q}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok.encode(text, add_special_tokens=False, return_tensors="pt")


def load_ref(folder):
    # This checkpoint requires LiquidAI's local modeling code. Pin the reviewed files.
    hashes = {
        "configuration_lfm3.py": "176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5",
        "lfm3_conv.py": "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4",
        "modeling_lfm3.py": "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab",
        "config.json": "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d",
    }
    for name, expected in hashes.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(
                "Expected LiquidAI/LFM3-1.7B revision f72dfe95, mismatch in " + name
            )

    return AutoModelForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(8)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = load_ref(args.model)
    if args.q4nx:
        from unpack_lfm3 import replace_weights

        replace_weights(model, args.q4nx)
    with args.output.open("x", encoding="utf8") as f:
        for c in cases():
            x = encode(tok, c["prompt"])
            y = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=48,
                do_sample=False,
                temperature=1.0,
                top_k=50,
                repetition_penalty=1.0,
            )
            generated = y[0, x.size(1) :].tolist()
            stopped = bool(generated and generated[-1] == tok.eos_token_id)
            raw = tok.decode(
                generated[:-1] if stopped else generated, skip_special_tokens=False
            )
            row = {
                "id": c["id"],
                "tokens": x.size(1),
                "input_sha256": hashlib.sha256(
                    x.numpy().astype("<i4").tobytes()
                ).hexdigest(),
                "generated": len(generated),
                "eos": stopped,
                "answer": raw,
                "correct": raw.strip() == c["expected"],
            }
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            print(c["id"], row["tokens"], row["correct"], repr(raw[:24]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model",
        type=Path,
        help="Local LiquidAI checkpoint with reviewed Python model code",
    )
    p.add_argument("output", type=Path)
    p.add_argument("--q4nx", type=Path)
    run(p.parse_args())
