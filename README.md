**OBSOLETE — No longer recommended.**

This patch is no longer maintained. For fast LFM3-1.7B prompt processing on Ryzen AI NPUs, see [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md), an independent project.

[Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md) is the better choice in every respect.

2026-12-27

| LFM3-1.7B | [Turbo (Q4NX)](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2/blob/8efa65c5f3809df8904fedb2cfa3837374622c45/model.q4nx) | [Artlite (QAD-Q4_0)](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf) | File size reduction |
| --- | ---: | ---: | ---: |
| Model file size | 1.61 GB | **1.05 GB** | **556 MB (34.6%)** |

## Attribution

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM). The patch targets AMD FastFlowLM revision `4ea2b6c71d697e6b8514b27a2c655684e220766f`. See [distribution and license details](NOTICES.md). The model is downloaded separately.
