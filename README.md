# LFM3-1.7B-NPU2-Turbo

[日本語](README.ja.md) · [Download for Windows x64](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/releases/download/v0.1.0/LFM3-1.7B-NPU2-Turbo-v0.1.0-windows-x64.zip) · [Release notes and SHA-256](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/releases/tag/v0.1.0)

Run LiquidAI's LFM3-1.7B locally on a Ryzen AI NPU (XDNA 2). This independent Windows patch accelerates prefill in [FastFlowLM v1.0.17](https://github.com/ROCm/FastFlowLM/tree/4ea2b6c71d697e6b8514b27a2c655684e220766f) with the original [LFM3-1.7B-NPU2](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2) weights. The [source build](#build-a-separate-runtime) also supports optional [DSpark decoding](#optional-dspark-decoding).

With the published v0.1.0 build (FastFlowLM v1.0.16) on a Ryzen AI 7 PRO 350, median request time across two passes of 56 prompts fell from **950.5 ms to 342.5 ms** with Turbo. Compatible took **721.8 ms** and reproduced all 112 original responses. Most prompts were 48–127 tokens long. [Results by input length](#median-request-time-by-input-length)

## Quick start for v0.1.0 (FastFlowLM v1.0.16)

Use Windows 11 x64, an XDNA 2 NPU with the XRT driver and `xrt-smi.exe`, and 64-bit Python 3.12. The Windows release includes the two rebuilt DLLs and the matching matrix kernel.

[Download the Windows ZIP](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/releases/download/v0.1.0/LFM3-1.7B-NPU2-Turbo-v0.1.0-windows-x64.zip), extract it to an empty folder and open PowerShell there. Skip the third line if you already have `lfm3:1.7b`.

```powershell
python -m pip install -r requirements.txt
python install.py
.\runtime\flm.exe pull lfm3:1.7b
python runtime.py runtime --profile turbo
```

The installer downloads the [official v1.0.16 Windows ZIP](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.16) (53 MB), checks its SHA-256 and assembles a separate `runtime` folder. It leaves existing installations alone. To reuse a downloaded ZIP, run `python install.py --stock-zip C:\Downloads\fastflowlm_1.0.16_windows_amd64.zip`. GitHub's source archive requires a [manual build](#build-a-separate-runtime).

The model download is about 1.6 GB. For a custom location, set `FLM_MODEL_PATH` to the parent of `models` before both pulling and launching. Use `--profile compatible` for the original prefill threshold and lower memory use.

### Send a request

Open a second PowerShell window. The local API uses `http://127.0.0.1:8341/v1` and model ID `lfm3:1.7b`.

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

The launcher sets the NPU to Performance mode, uses a 4,096-token context and disables prompt snapshots. Press Ctrl+C in the server window to stop it and restore the previous power mode.

## Choose a profile

| Profile | NPU prefill starts at | Retained layers | Host threads during CPU / NPU prefill |
| --- | ---: | ---: | ---: |
| `compatible` (default) | 128 tokens | 0 | 16 / 4 |
| `compact` | 48 tokens | 0 | 4 / 4 |
| `balanced` | 48 tokens | 8 | 4 / 4 |
| `turbo` | 48 tokens | 24 | 4 / 4 |
| `stock` (original release) | 128 tokens | 0 | Upstream default |

**Compatible** keeps the original CPU/NPU split. For CPU prefill, each thread expands one 32 KiB block of weights at a time. Eight token rows reuse the same block. The AVX-512 loop accumulates in the original order and rounds to BF16 after the last block. The launcher uses up to 16 logical CPUs for CPU prefill. At 128 tokens the NPU takes over, and the host loops around NPU dispatch use at most four threads. The thread limit applies only during that NPU prefill call.

**Compact, Balanced and Turbo** send 48–127 token prompts to the NPU as well. This can change the answer even with greedy decoding. Compact minimizes memory use. Balanced keeps the first eight layers of expanded projection weights between requests. Turbo keeps all 24 and benefits most from repeated requests.

Each layer needs five BF16 buffers totaling 122 MiB. Uncached layers share a single scratch set. Balanced adds 8 sets (976 MiB) over Compact. Turbo needs no scratch set, so it adds 23 (2,806 MiB). The launcher checks for 5 GiB of available RAM before starting Balanced and 7 GiB before Turbo. These checks allow headroom and do not measure peak memory. The weight cache holds no prompt or conversation state.

All four patched profiles use a 128-row GEMM tile, with 32 input rows per NPU row. The Windows host sequence, matrix kernel and prefill padding must agree. Sequence generation overlaps the output projection.

During NPU prefill, the host synchronizes only the active rows of each scratch buffer, including padding. Weight and KV cache synchronization still cover the full buffers. For the final token, the CPU unpacks each block directly into a matrix-vector product. This avoids building a 32 KiB panel and processing seven empty rows for a single token.

## Build a separate runtime

Tested on Windows 11 x64, Ryzen AI 7 PRO 350, XRT driver 32.0.20102.4480 and Python 3.12. Use Visual Studio 2022 C++ tools, CMake, Git and the XRT headers and import library. The kernel build needs the Linux Peano and MLIR-AIE environment pinned in the [upstream build guide](https://github.com/ROCm/FastFlowLM/blob/v1.0.17/flm-dev-kit/FLM_Xclbin/README.md).

Start with a clean checkout of this project. Extract the [FastFlowLM Windows x64 release](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.17) to a separate folder. The launcher checks the executable hash. Download the model once with the original executable.

```powershell
python -m pip install -r requirements.txt
$stock = 'C:\flm-v1.0.17'
& "$stock\flm.exe" pull lfm3:1.7b
git clone --depth 1 --branch v1.0.17 https://github.com/ROCm/FastFlowLM.git ..\FastFlowLM-1.0.17
python build.py prepare ..\FastFlowLM-1.0.17
python build.py build C:\dev\XRT\src\runtime_src\core\include C:\dev\xrtNPUfromDLL
```

Run `bash kernel.sh` from the project root in the Linux build environment with access to the prepared `build17` directory. It writes `build17/mm128.xclbin`. Back in PowerShell, stage into an unused directory and start the local server.

```powershell
python build.py stage $stock
python runtime.py runtime17
```

Pass `--profile balanced` or another profile name to override Compatible. Rebuild and stage into a fresh directory when upgrading from an earlier patch.

Use `http://127.0.0.1:8341/v1` with model ID `lfm3:1.7b`. Set `FLM_MODEL_PATH` to the parent of `models` for a nonstandard model location. The server uses a 4,096-token context and disables prompt snapshots. Ctrl+C stops the server and restores the previous NPU power mode.

### Optional sliding-window attention on the CPU

Run `python runtime.py runtime17 --swa auto` to use the CPU for the five sliding-window layers during NPU prefill when the pass ends within the first 512 context tokens. Longer passes use NPU attention throughout. Use `--swa cpu` to run sliding attention on the CPU for every prefill pass, including long inputs. Full attention, matrix products, the profile threshold and token generation keep their existing paths. These options require a rebuilt, patched runtime.

The default `--swa npu` preserves the decoding behavior measured below. Auto recovered the requested value in a 256-token example. Both modes retrieved 125 of 128 values in a [separate comparison](accuracy/README.md#sliding-attention-at-fixed-inputs). Neither reliably followed the four-digit output format.

### Optional DSpark decoding

Use the v1.0.17 build above. Install the [draft model](https://huggingface.co/FastFlowLM/LFM3-1.7B-DSpark-NPU2) alongside the base model, then start the server.

```powershell
& "$stock\flm.exe" pull lfm3-dspark:1.7b
python runtime.py runtime17 --profile turbo --dspark
```

Set the request model to `lfm3-dspark:1.7b`. Omit `--dspark` and use `lfm3:1.7b` for normal decoding. The [paired benchmark](DSPARK.md) covers both paths. Drafting can change greedy output and increase short-answer latency.

## Measurements on a Ryzen AI 7 PRO 350

FastFlowLM v1.0.16, Turbo v0.1.0, Windows 11, 32 GB RAM, AC power, NPU Performance mode. Each profile ran 56 prompts twice (19–1,582 input tokens). The second pass reversed both the profile order and the prompt order. The table shows warm medians from 560 requests in total.

| Profile | Private GiB | First text | Request end | Exact matches | Prompts changed vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock | 2.49 | 763.5 ms | 950.5 ms | 58/112 | 0/56 |
| compatible | 2.49 | 562.0 ms | 721.8 ms | 58/112 | 0/56 |
| compact | 2.48 | 419.5 ms | 544.9 ms | 56/112 | 3/56 |
| balanced | 3.44 | 346.6 ms | 473.9 ms | 56/112 | 3/56 |
| turbo | 5.23 | 213.2 ms | 342.5 ms | 56/112 | 3/56 |

The 48-token generation limit left one prompt without visible text on both passes in each profile. The first-text medians cover 110 visible responses per profile. All 112 requests count toward completion time and exact match. Private memory is the median of two end-of-pass readings for the server process.

Stock took 921.5 ms in the first pass and 994.3 ms in the second. Compatible took 724.6 and 720.6 ms respectively.

### Median request time by input length

| Input tokens | Unique prompts | Stock | Compatible | Compact | Balanced | Turbo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19–47 | 8 | 587.5 ms | 466.1 ms | 588.3 ms | 591.5 ms | 589.6 ms |
| 48–127 | 40 | 960.4 ms | 720.6 ms | 527.7 ms | 457.4 ms | 325.8 ms |
| 128–1,582 | 8 | 1150.5 ms | 1052.8 ms | 1057.0 ms | 941.5 ms | 955.7 ms |

All eight prompts with at least 128 tokens were table lookups. The overall median is dominated by the 40 prompts with 48–127 tokens.

### Long prompts on the Compatible profile

A [separate comparison](long.jsonl) repeated the same eight table lookups (182–1,582 tokens) in both orders. The previous build is the Compatible profile at `93a13b8`. All three builds used the same weights and 128-token threshold.

| Build | Private GiB | First text | Request end |
| --- | ---: | ---: | ---: |
| FastFlowLM v1.0.16 | 2.48 | 852.9 ms | 1,119.3 ms |
| Previous Compatible | 2.48 | 971.3 ms | 1,218.0 ms |
| Current Compatible | 2.48 | 769.7 ms | 1,019.5 ms |

Median completion time fell 16.3% from the previous build and 8.9% from stock. Current Compatible finished sooner in all 16 paired comparisons against each baseline. The three builds returned identical text, with 4 of 16 responses matching the requested format and value exactly. The timing comparison covers these table lookups only.

### Output checks

See the [BF16 and Q4NX comparison](accuracy/README.md) for task-level scores and the effect of changing where sliding-window attention runs during prefill.

Compatible matched the original responses in both passes. Compact, Balanced and Turbo also matched each other. Changing the number of retained layers introduced no additional output differences here.

Moving the NPU threshold from 128 to 48 tokens changed three answers even on the original binaries. With the threshold back at 128, all three matched again on the patched build. Both Python answers already failed strict matching on stock. The Japanese scheduling answer added an explanation to the correct time. These results do not guarantee equivalence on unseen prompts.

[Layer checks](layers.jsonl) cover three CPU prefill prompts (56, 65 and 84 tokens) and three NPU prefill prompts (128, 129 and 1,582 tokens). Stock and Compatible produced identical SHA-256 hashes for the BF16 residuals after each of the 24 layers, across all 144 comparisons. The check runs each prompt in a fresh process and discards the tensors.

[Nine additional table lookups](passes.jsonl) exercise the 128-token switch, the 256-token tile boundary and the 2,048-token pass boundary. Every profile matched stock for all nine inputs, including the wrong answer at 256 tokens (2106 for key K009, whose value is 1486). These checks use one run per length and profile and are excluded from the timing tables.

See [measurements by input length](summary.json), [individual responses](results.jsonl) and [prompts with expected answers](cases.json).

## Reproduce the comparison

Use the v0.1.0 tag and FastFlowLM v1.0.16 for the historical results below. For the new comparison, see [DSpark measurements](DSPARK.md).

```powershell
python benchmark.py $stock runtime runs.jsonl
python summarize.py runs.jsonl
python check_layers.py $stock runtime checks.jsonl
python check_passes.py $stock runtime boundaries.jsonl
```

To repeat the long comparison, stage the build from `93a13b8` separately in `runtime-previous` and run the following commands from the current checkout.

```powershell
python benchmark.py $stock runtime runs-long.jsonl --long-only --previous runtime-previous --order stock,previous,compatible,compatible,previous,stock
python summarize.py runs-long.jsonl --long-only
```

Use AC power. Each pass starts a fresh server and warms it once. Each profile sees the same 56 prompts in both orders. Use a new file for each output path. The suite covers short questions, Python expressions, Japanese field extraction, invoice IDs, ticket classification and table lookup. Several groups use parameterized variants. Treat this as a regression suite. It cannot estimate general model accuracy.

The client uses greedy decoding, a 48-token output limit and no prompt reuse. Time to first visible text excludes responses with no visible text. End-to-end time includes those requests. Exact match strips outer whitespace only. Extra explanations fail even if they contain the correct number. Private bytes are sampled on the server process after each pass. The system memory delta can also include unrelated activity.

## Attribution

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM). The patch targets AMD FastFlowLM revision `4ea2b6c71d697e6b8514b27a2c655684e220766f`. See [distribution and license details](NOTICES.md). The model is downloaded separately.
