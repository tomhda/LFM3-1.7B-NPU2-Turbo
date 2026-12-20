"""Compare 24 residual streams and the first token on selected prompts."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from accuracy import cases, encode, load_ref
from benchmark import ask
from runtime import server
from unpack_lfm3 import replace_weights


def first(tok, logits):
    pair = logits.reshape(-1).float().topk(2)
    return {
        "top": tok.decode([pair.indices[0].item()]),
        "second": tok.decode([pair.indices[1].item()]),
        "gap": float(pair.values[0] - pair.values[1]),
    }


@torch.inference_mode()
def run(a):
    torch.set_num_threads(8)
    questions = {c["id"]: c["prompt"] for c in cases()}
    if a.output.exists():
        raise FileExistsError(a.output)
    with tempfile.TemporaryDirectory() as td:
        dumps = []
        for i, key in enumerate(a.ids):
            text = questions[key]
            folder = Path(td) / str(i)
            folder.mkdir()
            with server(a.runtime, "compatible", trace_dir=folder) as (url, _, _):
                y = ask(url, text)
            print("Captured", key, y["tokens"], flush=True)
            dumps.append((key, folder, y))
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        model = load_ref(a.model)
        replace_weights(model, a.q4nx)
        with a.output.open("x", encoding="utf8") as out:
            for key, folder, y in dumps:
                ids = encode(tok, questions[key])
                row = compare_prompt(key, folder, y, ids, model, tok)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                print(
                    key,
                    row["embedding_equal"],
                    row["relative_l2_by_layer"][-1],
                    flush=True,
                )


def compare_prompt(key, folder, y, ids, model, tok):
    n = ids.size(1)
    if n > 2048:
        raise ValueError("Only one prefill pass supported for layer dumps")
    if y["tokens"] != n:
        raise ValueError("Prompt length mismatch")

    def read_tensor(name):
        path = folder / (name + ".bf16")
        if path.stat().st_size != 4096 * n:
            raise ValueError("Dump size mismatch")
        return torch.from_file(str(path), size=n * 2048, dtype=torch.bfloat16).view(
            1, n, 2048
        )

    emb_match = None
    if n < 128:
        emb_match = torch.equal(read_tensor("embed"), model.model.embed_tokens(ids))
        if not emb_match:
            raise ValueError("Input embeddings differ")
    distances = []

    def compare(layer, inputs, result):
        reference = read_tensor("layer" + str(len(distances))).float()
        rel = float((reference - result.float()).norm() / reference.norm())
        distances.append(round(rel, 7))

    hooks = [layer.register_forward_hook(compare) for layer in model.model.layers]
    try:
        h = model.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=True,
        ).last_hidden_state[:, -1, :]
    finally:
        for hook in hooks:
            hook.remove()
    if len(distances) != 24:
        raise ValueError("Missing layer")
    from_flm = model.model.embedding_norm(read_tensor("layer23")[:, -1, :])
    predictions = {
        "torch": first(tok, model.lm_head(h)),
        "flm_residual": first(tok, model.lm_head(from_flm)),
        "lookup_as_head": first(
            tok,
            torch.nn.functional.linear(h, model.model.embed_tokens.weight),
        ),
    }
    return {
        "id": key,
        "tokens": n,
        "embedding_equal": emb_match,
        "flm_answer": y["answer"],
        "relative_l2_by_layer": distances,
        **predictions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "q4nx", "runtime", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("ids", nargs="+")
    run(parser.parse_args())
