"""Read the LFM3-1.7B-NPU2 package as BF16 tensors for a CPU reference."""

import torch
from safetensors import safe_open


def expand(blocks, signed):
    # Q4NX on disk uses 32 output rows by 256 input features per block.
    # Scales and additive offsets each hold eight groups of 32 BF16 values.
    if blocks.dtype != torch.int8 or blocks.ndim != 2 or blocks.size(1) != 5120:
        raise ValueError("Unexpected Q4NX block layout")
    params = blocks[:, :1024].view(torch.bfloat16).reshape(-1, 2, 8, 1, 32).float()
    packed = blocks[:, 1024:].view(torch.uint8).reshape(-1, 2, 256, 8)
    codes = torch.stack([packed & 15, packed >> 4], dim=-1).reshape(-1, 2, 256, 16)
    codes = codes.permute(0, 2, 1, 3).reshape(-1, 8, 32, 32)
    if signed:
        codes = (codes ^ 8).to(torch.int8) - 8
    return (
        (codes.float() * params[:, 0] + params[:, 1])
        .to(torch.bfloat16)
        .reshape(-1, 256, 32)
    )


def fill(target, blocks, signed):
    if blocks.dtype == torch.bfloat16:
        if list(target.shape) != list(blocks.shape) and not (
            tuple(target.shape) == (2048, 1, 7) and tuple(blocks.shape) == (2048, 7)
        ):
            raise ValueError("Unexpected BF16 shape")
        target.copy_(blocks.reshape_as(target))
        return
    rows, cols = target.shape
    if rows % 32 or cols % 256 or blocks.size(0) != (rows // 32) * (cols // 256):
        raise ValueError("Unexpected quantized matrix dimensions")
    cols_per_band = cols // 256
    for r in range(0, rows, 1024):
        group = blocks[r // 32 * cols_per_band : (r + 1024) // 32 * cols_per_band]
        expanded = expand(group, signed)
        target[r : r + 1024].copy_(
            expanded.reshape(-1, cols, 32).transpose(1, 2).reshape(-1, cols)
        )


@torch.no_grad()
def replace_weights(model, path):
    # The package stores the lookup table and output projection separately.
    model.lm_head.weight = torch.nn.Parameter(
        torch.empty_like(model.model.embed_tokens.weight), requires_grad=False
    )
    with safe_open(str(path), framework="pt", device="cpu") as data:
        expected = {
            ("model.token_embd.weight" if k == "model.embed_tokens.weight" else k): p
            for k, p in model.named_parameters()
        }
        if set(expected) != set(data.keys()):
            raise ValueError(f"Parameter mismatch {set(expected) ^ set(data.keys())}")
        for name, target in expected.items():
            fill(target, data.get_tensor(name), signed=name != "lm_head.weight")
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        raise ValueError("Output matrix is still tied to input embeddings")
