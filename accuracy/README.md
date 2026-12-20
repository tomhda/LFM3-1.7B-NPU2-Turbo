# LFM3-1.7B accuracy on Ryzen AI 7 PRO 350

The 256-token table lookup exposed a change in the answer with the same model file. Switching only sliding-window attention during prefill changed the output from the last row's value, `2106`, to the requested row, `K009 = 1486`. The wider test below gives little reason to change the default.

## Three paths through the same 56 prompts

| Task | LiquidAI BF16 on CPU | Unpacked Q4NX on CPU | FastFlowLM Compatible |
| --- | ---: | ---: | ---: |
| Short questions | 4 | 3 | 4 |
| Python expressions | 2 | 3 | 3 |
| Invoice IDs | 0 | 8 | 8 |
| Shipping numbers | 8 | 6 | 6 |
| Ticket labels | 3 | 5 | 5 |
| Meeting times | 0 | 1 | 1 |
| Table lookups | 2 | 2 | 2 |
| **Exact matches** | **19/56** | **28/56** | **29/56** |

Each row covers eight examples. The score requires the entire response to equal the expected answer after trimming outer whitespace. A response containing the right value and extra prose fails. All eight BF16 invoice responses contained the expected ID. The four cases where BF16 passed and Compatible failed were the following.

| Prompt | Expected | Unpacked Q4NX | Compatible |
| --- | --- | --- | --- |
| Is 19 prime? | yes | no | No visible text at the 48-token limit |
| Largest number | 98 | Sentence containing 98 | Same sentence |
| Shipping 37 | 8396 | 346 8396 | 346 8396 |
| Shipping 45 | 8542 | 348 8542 | 348 8542 |

BF16 and Compatible passed 15 of the same prompts. Only BF16 passed 4, only Compatible passed 14, and both failed 23. Replaying Q4NX in PyTorch and running it in Compatible gave the same pass/fail result on 55/56 prompts. Only Compatible spelled the reading of 北海道 correctly. Matching grades can mask different answers.

The [LiquidAI BF16 checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5) and [FastFlowLM package](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2/blob/e21accc3f02fcbabae964d50082eea595c1642c1/README.md) differ in more than precision. The package derives from the QAD Q4_0 model. Its BF16 token lookup and Q4_1 output projection are stored separately. This comparison cannot isolate the effect of rounding the original weights to four bits.

[Unpacking](../unpack_lfm3.py) replaces every named parameter in the same PyTorch architecture. It expands the signed projection blocks and unsigned output blocks into BF16 tensors, preserving the separate lookup and output matrices. FastFlowLM uses different kernels, accumulation, decoding and response handling. The PyTorch run is a numerical reference, with no claim of bit equivalence.

## What changed at 256 tokens

The [three prompts](../check_passes.py) ask for K009 in the same 30-row table. Small wording changes produce different lengths. Only comparisons **within a column** hold the input fixed. Values below summarize the [raw text and layer hashes](stages.jsonl) from two runs in opposite orders.

| NPU operations during prefill | 255 | 256 | 257 |
| --- | ---: | ---: | ---: |
| None | 1486 | 1486 | 1486 |
| Matrix operations | 1486 | 1486 | 2106 |
| Matrix operations and full attention | 1486 | 1486 | 1486 |
| Matrix operations, full and sliding-window attention | 1486 | 2106 | 1486 |

For the last two rows at 256 tokens, the first four residual tensors matched. The first difference appeared at layer index 4, the first sliding-window layer. Within each mode, all 24 hashes repeated exactly. This identifies a sensitive execution choice. It does not establish a kernel defect or a general failure at 256 tokens. The 257-token case also changed when full attention moved to the NPU.

The [layer probe](layers.jsonl) compared unpacked PyTorch and Compatible across 13 prompts. On the 256-token input, the same PyTorch final normalization and output projection favored the token `K` over `210` by 0.25 logits for the PyTorch residual. With the FastFlowLM residual, `210` led `K` by 0.375. These scores are reconstructed from residuals. They exclude the runtime's own final projection. The original BF16 model first suggested 1986 and then wrote the right row before hitting the output limit.

The probe records the relative L2 distance of each residual tensor, normalized by the FastFlowLM tensor norm. It also scores the input embedding matrix as a diagnostic output head. A zero logit gap denotes a tie, where the displayed top token can differ from greedy decoding.

## Does moving sliding-window attention to the CPU help?

We asked for every key in two tables of 30 rows each, using 256 input tokens throughout. The first table includes the original failure. The second uses a different sequence of values. The second run reversed both mode and key order. The value score requires the expected number to be the only distinct four-digit number in the answer, so a repetition is allowed.

| Sliding-window attention | Table A value | Table B value | Value total | Exact total |
| --- | ---: | ---: | ---: | ---: |
| CPU | 28/30 | 29/30 | 57/60 | 16/60 |
| NPU | 26/30 | 29/30 | 55/60 | 17/60 |

The CPU path recovered two values on table A. Both paths missed the same key on table B. These related synthetic queries are a diagnostic sample. The default still uses NPU sliding-window attention. [All 120 responses](lookup.jsonl)

## Reproduce

Use the [staged runtime](../README.md) and separate CPU reference dependencies. The recorded environment used Windows 11, Python 3.12, PyTorch 2.12.1+cpu, Transformers 5.19.0 and safetensors 0.8.0. The script loads local model code from the pinned LiquidAI revision. Review that code before running it. Keep downloaded model files outside the repository.

```powershell
$ref = '..\lfm3-bf16'
hf download LiquidAI/LFM3-1.7B --revision f72dfe953f534820b0cbbbff63b003fd2d43ced5 --include '*.py' --include '*.json' --include '*.jinja' --include 'model.safetensors' --local-dir $ref
$q = Join-Path $env:FLM_MODEL_PATH 'models\LFM3-1.7B-NPU2\model.q4nx'
python accuracy.py $ref runs_bf16.jsonl
python accuracy.py $ref runs_unpack.jsonl --q4nx $q
python diagnose_layers.py $ref $q runtime runs_trace.jsonl short-3 short-5 short-6 python-11 python-13 invoice-18 category-20 shipping-37 schedule-39 boundary-128 boundary-129 boundary-256 table-56
python check_stages.py runtime runs_stages.jsonl
python check_lookup.py runtime runs_lookup.jsonl
python accuracy_report.py
python -m unittest
```

Run from the project root with new output paths. Set FLM_MODEL_PATH to the folder containing models. The report and tests read the checked-in data. The two CPU paths ran once per question with greedy decoding, thinking disabled, repetition penalty 1.0, and up to 48 new tokens. Their prompt ID hashes matched on all 65 inputs. Compatible used the same prompt texts, tokenizer file, token counts and requested settings. All nine host-prefill embedding dumps in the probe matched. NPU prefill does not emit the embedding dump. PyTorch records decoded text excluding the terminal EOS, while FastFlowLM reports visible streamed content. The nine boundary cases are separate from the main score.

[BF16 outputs](bf16.jsonl) · [Unpacked outputs](unpacked.jsonl) · [Compatible runs](../results.jsonl) · [Boundary checks](../passes.jsonl) · [Scores and changed cases](summary.json)
