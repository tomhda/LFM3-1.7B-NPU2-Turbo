# LFM3-1.7B-NPU2-Turbo v0.1.0

[English guide](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/blob/v0.1.0/README.md) · [日本語ガイド](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/blob/v0.1.0/README.ja.md) · [Notices](NOTICES.md)

Windows 11 x64 · Ryzen AI XDNA 2 · XRT · Python 3.12 x64

Extract to a fresh folder and open PowerShell there. Skip the model download if you already have `lfm3:1.7b`.

新しいフォルダに展開し、そこでPowerShellを開きます。すでに `lfm3:1.7b` を取得していれば、3行目は省略できます。

```powershell
python -m pip install -r requirements.txt
python install.py
.\runtime\flm.exe pull lfm3:1.7b
python runtime.py runtime --profile turbo
```

The installer downloads the original FastFlowLM v1.0.16 ZIP and verifies it before creating `runtime/`. Use `--profile compatible` for lower memory use and the original prefill threshold. Stop with Ctrl+C.

インストーラーは公式FastFlowLM v1.0.16のZIPを取得して照合し、専用の `runtime/` を作成します。メモリを抑えて公式と同じトークン数でNPUに切り替えるには `--profile compatible` を指定します。終了はCtrl+Cです。

| API | Model |
| --- | --- |
| `http://127.0.0.1:8341/v1` | `lfm3:1.7b` |
