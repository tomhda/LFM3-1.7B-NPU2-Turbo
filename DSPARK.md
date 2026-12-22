# FastFlowLM v1.0.17 と DSpark

**短答にはTurbo単独、コード生成にはDSpark併用が有力です。** Pythonの関数を最後まで生成する時間は、公式の重みで7.10秒から5.17秒に短縮しました。日本語のメール作成では4.64秒から5.06秒に延びました。いずれも1題を各設定で1回測った結果です。DSparkは任意で有効にできます。

## 入力処理と短答

Ryzen AI 7 PRO 350、メモリ32 GB、Windows、AC接続、NPU Performanceモードで測定しました。[FastFlowLMの重み](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2)と[DSparkの重み](https://huggingface.co/FastFlowLM/LFM3-1.7B-DSpark-NPU2/tree/481781d7367bfd298dce31e48a89586a6b658a62)を使用しています。

| 構成 | 入力処理 | 最初の文字 | 応答完了 | 専用メモリ |
|---|---:|---:|---:|---:|
| 標準 | 541.6 ms | 563.9 ms | 684.6 ms | 2.48 GiB |
| 標準＋DSpark | 557.2 ms | 565.0 ms | 757.7 ms | 3.06 GiB |
| Turbo | 223.3 ms | 243.8 ms | 388.9 ms | 5.22 GiB |
| Turbo＋DSpark | 234.1 ms | 243.2 ms | 494.5 ms | 5.79 GiB |

[短答12問](cases.json)を各構成で2周しました。入力処理はサーバーが返す `prefill_duration_ttft`、最初の文字と応答完了はクライアントの実測で、それぞれ24件の中央値です。専用メモリは各周の最後に読んだサーバープロセスのPrivate Bytesの中央値です。ピークやNPU専用の使用量は測っていません。

| 入力トークン数 | 標準の最初の文字 | Turboの最初の文字 |
|---|---:|---:|
| 19〜24 | 248.7 ms | 239.6 ms |
| 55〜84 | 599.7 ms | 231.2 ms |
| 182〜1,582 | 923.8 ms | 697.1 ms |

各区間は4問を2周。Turboは48トークンからNPUで入力を処理し、標準版は128トークンから切り替わります。全構成で短答の本文は一致し、指定の書式で正答したのは各12/24件でした。空回答と上限到達はありませんでした。

## 生成速度

| お題 | 標準 | 標準＋DSpark | Turbo | Turbo＋DSpark |
|---|---:|---:|---:|---:|
| 連番 | 42.5 | 105.0 | 45.6 | 103.9 |
| Pythonの関数 | 42.3 | 59.2 | 45.1 | 58.9 |
| 日本語のメール | 42.5 | 35.9 | 45.5 | 40.6 |

単位はtok/s。各1題を2周し、生成トークン数の合計をサーバーのデコード時間の合計で割りました。全件が96トークンの上限に達しています。DSparkの有無でコードとメールの本文が変わりました。連番は一致しました。

上限を512に引き上げた別測定では、Turbo単独とDSpark併用で生成したPython関数がどちらも1,004件の配列結合テストに合格しました。出力はそれぞれ306、307トークンです。メールは195、188トークンで終了しました。

## 再現方法

[ビルドとDSparkの準備](README.md#optional-dspark-decoding)を済ませ、サーバーを停止してから実行します。モデルの保存先を変更する場合は `FLM_MODEL_PATH` を `models` の親フォルダに指定します。

```powershell
python dspark.py $stock runtime17 runs-dspark.jsonl
python summarize_dspark.py runs-dspark.jsonl
```

[測定スクリプト](dspark.py)は短答12問と生成3問を各構成で2周し、2周目は構成と出題の順番を逆にします。起動とウォームアップは集計から除外します。コンテキストは4,096、思考オフ、temperature 0、top_k 1、seed 1234、プロンプト再利用なし。短答は最大48、生成は最大96トークンです。512トークンの追加測定はこの集計に含めていません。DSpark使用時にはログでNPUの候補生成と8行の検証処理を確認します。

## English summary

On a Ryzen AI 7 PRO 350, Turbo alone had the lowest median short-answer latency. Adding DSpark increased it from 388.9 to 494.5 ms and raised private memory by 0.57 GiB. In the 96-token runs, DSpark improved counting and Python generation but slowed Japanese email drafting. All 24 short answers matched across configurations. Greedy code and email outputs changed. These are small workload samples.

Build against FastFlowLM v1.0.17 and run the two commands above to repeat the paired test. The first table reports server prefill time, client time to first text, client request duration and end-of-pass private memory. The last table reports decode tokens per second.
