**開発終了・新規利用非推奨**

開発を終了しました。Ryzen AI NPUでLFM3-1.7Bの入力を高速に処理する別の実装として、[Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md) があります。

あらゆる点で [Artlite](https://github.com/artlite-project/artlite/blob/main/docs/models/lfm3.md) のほうが優れた選択肢です。

2026-12-27

| LFM3-1.7B | [Turbo (Q4NX)](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2/blob/8efa65c5f3809df8904fedb2cfa3837374622c45/model.q4nx) | [Artlite (QAD-Q4_0)](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf) | 容量の差 |
| --- | ---: | ---: | ---: |
| モデルファイル容量 | 1.61 GB | **1.05 GB** | **556 MB (34.6%)** |

## ソースと配布条件

[ソースの差分](turbo.patch) · [配布物とライセンス](NOTICES.md)

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)
