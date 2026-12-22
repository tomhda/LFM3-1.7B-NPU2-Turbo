# LFM3-1.7B-NPU2-Turbo

[English](README.md) · [Windows版をダウンロード](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/releases/download/v0.1.0/LFM3-1.7B-NPU2-Turbo-v0.1.0-windows-x64.zip) · [リリース情報とSHA-256](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/releases/tag/v0.1.0)

LiquidAIのLFM3-1.7BをWindowsのRyzen AI NPU（XDNA 2）で動かすために、FastFlowLMの入力処理を高速化しました。[公式NPU版](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2)の重みをそのまま使います。v1.0.17対応の[ソース版](README.md#build-a-separate-runtime)では、[DSparkによる投機的デコード](DSPARK.md)も選べます。

公開中のv0.1.0（FastFlowLM v1.0.16）で、Ryzen AI 7 PRO 350を使って56問を2周したところ、応答完了までの中央値は公式版の950.5ミリ秒から、Compatibleで721.8ミリ秒、Turboで342.5ミリ秒になりました。Compatibleでは112件すべての回答が公式版と一致しました。

## Windowsで公開版のv0.1.0を試す

Windows 11 x64、XDNA 2対応のRyzen AI、XRTの `xrt-smi.exe` が使えるNPUドライバー、64ビット版Python 3.12で検証しています。ZIP版ではコンパイラーもLinux環境も不要です。

1. [Windows用ZIP](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/releases/download/v0.1.0/LFM3-1.7B-NPU2-Turbo-v0.1.0-windows-x64.zip)を新しいフォルダに展開し、その中でPowerShellを開きます。GitHubの「Source code」にはビルド済みのファイルがありません。
2. 以下を実行します。すでに `lfm3:1.7b` がある場合、3行目は省略できます。

```powershell
python -m pip install -r requirements.txt
python install.py
.\runtime\flm.exe pull lfm3:1.7b
python runtime.py runtime --profile turbo
```

`install.py` は[公式v1.0.16](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.16)のWindows用ZIP（約53 MB）を取得し、SHA-256を照合して専用の `runtime` を作ります。公式ZIPを手元に用意した場合は `python install.py --stock-zip C:\Downloads\fastflowlm_1.0.16_windows_amd64.zip` も使えます。既存のインストールは上書きしません。

モデル本体は約1.6 GBです。保存先を指定する場合は、取得と起動の前に `$env:FLM_MODEL_PATH` を `models` の親フォルダに設定してください。

## リクエストを送る

起動したまま別のPowerShellで実行します。接続先は `http://127.0.0.1:8341/v1`、モデル名は `lfm3:1.7b` です。

```powershell
$body = @{
  model = 'lfm3:1.7b'
  messages = @(@{role = 'user'; content = 'Convert 3 hours into minutes. Digits only.'})
  temperature = 0
  think = $false
  max_tokens = 48
  stream = $false
} | ConvertTo-Json -Depth 5
$response = Invoke-WebRequest -UseBasicParsing -Method Post -Uri 'http://127.0.0.1:8341/v1/chat/completions' -ContentType 'application/json' -Body $body
$r = [Text.Encoding]::UTF8.GetString($response.RawContentStream.ToArray()) | ConvertFrom-Json
$r.choices[0].message.content
```

コンテキストは4,096トークンで、プロンプトの再利用は無効です。実行中はNPUをPerformanceモードにします。起動した画面でCtrl+Cを押すとサーバーを終了し、以前の電力モードに戻します。

## ソース版でDSparkを試す

[ビルド手順](README.md#build-a-separate-runtime)に沿ってFastFlowLM v1.0.17用の `runtime17` を作成し、標準版のフォルダを `$stock` に指定します。

```powershell
& "$stock\flm.exe" pull lfm3-dspark:1.7b
python runtime.py runtime17 --profile turbo --dspark
```

リクエストのモデル名も `lfm3-dspark:1.7b` に変更します。短答はTurbo単独で速く、連番やコード生成はDSpark併用で速くなりました。[実測値と回答の違い](DSPARK.md)を参照してください。

## プロファイルの選び方

`--profile` で切り替えます。指定を省くと `compatible` です。以下はv0.1.0、Windows 11、メモリ32 GB、AC接続、ドライバー32.0.20102.4480での実測です。

| 設定 | NPUで入力処理を始める長さ | プロセスの専用メモリ | 最初の文字 | 応答完了 | 公式版と回答が異なる設問 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 公式 v1.0.16 | 128 | 2.49 GiB | 763.5 ms | 950.5 ms | — |
| `compatible` | 128 | 2.49 GiB | 562.0 ms | 721.8 ms | 0/56 |
| `compact` | 48 | 2.48 GiB | 419.5 ms | 544.9 ms | 3/56 |
| `balanced` | 48 | 3.44 GiB | 346.6 ms | 473.9 ms | 3/56 |
| `turbo` | 48 | 5.23 GiB | 213.2 ms | 342.5 ms | 3/56 |

- **Compatible** は公式版と同じ長さでCPUとNPUを切り替えます。CPU側では展開した重みを8行で再利用します。
- **Compact** は48トークンからNPUを使い、展開した重みをリクエスト間で保持しません。
- **Balanced** は先頭8層、**Turbo** は全24層の展開済み重みを保持します。起動時にそれぞれ5 GiB、7 GiB以上の空きメモリを確認します。

各設定でウォームアップ後に同じ56問を2周し、2周目は設定順と出題順を反転しました。最初の文字は表示があった110件、応答完了は全112件の中央値です。指定の答えに完全一致した回数は公式版とCompatibleが58/112、ほかは56/112です。

入力の長さで効果が変わります。56問中40問を占める48〜127トークンでは、公式版960.4 ms、Turbo 325.8 ms。128〜1,582トークンの8問では、公式版1,150.5 ms、Turbo 955.7 msでした。長い文章の生成速度はこの比較から判断できません。

[計測条件と実装](README.md#measurements-on-a-ryzen-ai-7-pro-350) · [設問](cases.json) · [回答と測定値](results.jsonl)

## Sliding Window Attentionの切り替え

`--swa auto` はNPUで入力処理をする際に、その処理区間の末尾が先頭から512トークン以内なら、5層のSliding Window AttentionをCPUで計算します。`--swa cpu` では長文でもCPUで計算します。どちらもFull Attentionやトークン生成の経路は変えません。

既定は `--swa npu` です。Autoでは一部の計算誤差が小さくなりましたが、新しい表128問で正しい値を返したのはどちらも125問でした。[精度検証](accuracy/README.md)

## ソースと配布条件

[ビルド手順](README.md#build-a-separate-runtime) · [ソースの差分](turbo.patch) · [配布物とライセンス](NOTICES.md)

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)
