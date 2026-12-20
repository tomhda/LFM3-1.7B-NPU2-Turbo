# LFM3-1.7B-NPU2-Turbo

An experimental Windows patch for [FastFlowLM v1.0.16](https://github.com/ROCm/FastFlowLM/tree/4bbd15c1e91b1e10bfaa334910257af880f62cb3) on Ryzen AI XDNA 2. It runs the original [LFM3-1.7B-NPU2](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2) weights. The patch targets the text model only. Keep the modified libraries separate from the general FastFlowLM installation.

## Choose a profile

| Profile | NPU prefill starts at | Retained layers | Host threads on the test PC |
| --- | ---: | ---: | ---: |
| `compatible` (default) | 128 tokens | 0 | 16 |
| `compact` | 48 tokens | 0 | 4 |
| `balanced` | 48 tokens | 8 | 4 |
| `turbo` | 48 tokens | 24 | 4 |
| `stock` (original release) | 128 tokens | 0 | Upstream default |

**Compatible** keeps the original CPU/NPU split. For CPU prefill, each thread expands one 32 KiB block of weights at a time. Eight token rows reuse the same block. The AVX-512 loop accumulates in the original order and rounds to BF16 after the last block. The launcher uses up to 16 logical CPUs for this profile.

**Compact, Balanced and Turbo** send 48–127 token prompts to the NPU as well. This can change the answer even with greedy decoding. Compact minimizes memory use. Balanced keeps the first eight layers of expanded projection weights between requests. Turbo keeps all 24 and benefits most from repeated requests.

Each layer needs five BF16 buffers totaling 122 MiB. Uncached layers share a single scratch set. Balanced adds 8 sets (976 MiB) over Compact. Turbo needs no scratch set, so it adds 23 (2,806 MiB). The launcher checks for 5 GiB of available RAM before starting Balanced and 7 GiB before Turbo. These checks allow headroom and do not measure peak memory. The weight cache holds no prompt or conversation state.

All four patched profiles use a 128-row GEMM tile, with 32 input rows per NPU row. The Windows host sequence, matrix kernel and prefill padding must agree. Sequence generation overlaps the output projection.

## Build a separate runtime

Tested on Windows 11 x64, Ryzen AI 7 PRO 350, XRT driver 32.0.20102.4480 and Python 3.12. Use Visual Studio 2022 C++ tools, CMake, Git and the XRT headers and import library. The kernel build needs the Linux Peano and MLIR-AIE environment pinned in the [upstream build guide](https://github.com/ROCm/FastFlowLM/blob/v1.0.16/flm-dev-kit/FLM_Xclbin/README.md).

Start with a clean checkout of this project. Extract the [FastFlowLM Windows x64 release](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.16) to a separate folder. The launcher checks the executable hash. Download the model once with the original executable.

```powershell
python -m pip install -r requirements.txt
$stock = 'C:\flm-v1.0.16'
& "$stock\flm.exe" pull lfm3:1.7b
git clone --depth 1 --branch v1.0.16 https://github.com/ROCm/FastFlowLM.git ..\FastFlowLM-1.0.16
python build.py prepare ..\FastFlowLM-1.0.16
python build.py build C:\dev\XRT\src\runtime_src\core\include C:\dev\xrtNPUfromDLL
```

Run `bash kernel.sh` from the project root in the Linux build environment with access to the prepared `build` directory. It writes `build/mm128.xclbin`. Back in PowerShell, stage into an unused directory and start the local server.

```powershell
python build.py stage $stock
python runtime.py runtime
```

Pass `--profile balanced` or another profile name to override Compatible. Rebuild and stage into a fresh directory when upgrading from an earlier patch.

Use `http://127.0.0.1:8341/v1` with model ID `lfm3:1.7b`. Set `FLM_MODEL_PATH` to the parent of `models` for a nonstandard model location. The server uses a 4,096-token context and disables prompt snapshots. Ctrl+C stops the server and restores the previous NPU power mode.

## Measurements on a Ryzen AI 7 PRO 350

Windows 11, 32 GB RAM, AC power, NPU Performance mode. Each profile ran 56 prompts twice (19–1,582 input tokens). The second pass reversed both the profile order and the prompt order. The table shows warm medians from 560 requests in total.

| Profile | Private GiB | First text | Request end | Exact matches | Prompts changed vs stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock | 2.48 | 653.2 ms | 869.9 ms | 58/112 | 0/56 |
| compatible | 2.49 | 561.5 ms | 722.4 ms | 58/112 | 0/56 |
| compact | 2.48 | 483.4 ms | 614.0 ms | 56/112 | 3/56 |
| balanced | 3.44 | 395.1 ms | 522.1 ms | 56/112 | 3/56 |
| turbo | 5.23 | 251.5 ms | 395.4 ms | 56/112 | 3/56 |

The 48-token generation limit left one prompt without visible text on both passes in each profile. The first-text medians cover 110 visible responses per profile. All 112 requests count toward completion time and exact match. Private memory is the median of two end-of-pass readings for the server process.

Stock varied from 783.1 ms in the first pass to 958.1 ms in the second. Compatible took 714.6 and 741.8 ms respectively. Both comparisons favored Compatible, but the size of the improvement varied.

### Median request time by input length

| Input tokens | Unique prompts | Stock | Compatible | Compact | Balanced | Turbo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19–47 | 8 | 594.6 ms | 474.7 ms | 591.6 ms | 582.8 ms | 757.7 ms |
| 48–127 | 40 | 839.0 ms | 718.0 ms | 594.2 ms | 504.9 ms | 348.4 ms |
| 128–1,582 | 8 | 1174.3 ms | 1292.8 ms | 1064.4 ms | 964.0 ms | 902.1 ms |

Compatible was fastest below 48 tokens. Turbo was fastest in both longer groups. All eight prompts in the 128+ group were table lookups. Compatible took 10.1% longer than stock on that group. The overall median is dominated by the 40 prompts with 48–127 tokens.

### Output checks

Compatible matched the original responses in both passes. Compact, Balanced and Turbo also matched each other. Changing the number of retained layers introduced no additional output differences here.

Moving the NPU threshold from 128 to 48 tokens changed three answers even on the original binaries. With the threshold back at 128, all three matched again on the patched build. Both Python answers already failed strict matching on stock. The Japanese scheduling answer added an explanation to the correct time. These results do not guarantee equivalence on unseen prompts.

[Layer checks](layers.jsonl) cover the three affected prompts (56, 65 and 84 tokens). Stock and Compatible produced identical SHA-256 hashes for the BF16 residuals after each of the 24 CPU prefill layers, across all 72 comparisons. The check runs each prompt in a fresh process and discards the tensors.

[Four additional table lookups](passes.jsonl) span the 2,048-token prefill boundary at 2,047, 2,048, 2,049 and 3,072 tokens. Every profile returned the same text as stock for each length. Each answer contained the correct value (7221), but all included extra text. These single runs per length and profile are excluded from the latency and exact-match tables.

See [measurements by input length](summary.json), [individual responses](results.jsonl) and [prompts with expected answers](cases.json).

## Reproduce the comparison

```powershell
python benchmark.py $stock runtime runs.jsonl
python summarize.py runs.jsonl
python check_layers.py $stock runtime checks.jsonl
python check_passes.py $stock runtime boundaries.jsonl
```

Use AC power. Each pass starts a fresh server and warms it once. Each profile sees the same 56 prompts in both orders. Use a new file for each output path. The suite covers short questions, Python expressions, Japanese field extraction, invoice IDs, ticket classification and table lookup. Several groups use parameterized variants. Treat this as a regression suite. It cannot estimate general model accuracy.

The client uses greedy decoding, a 48-token output limit and no prompt reuse. Time to first visible text excludes responses with no visible text. End-to-end time includes those requests. Exact match strips outer whitespace only. Extra explanations fail even if they contain the correct number. Private bytes are sampled on the server process after each pass. The system memory delta can also include unrelated activity.

## Attribution

The patch modifies AMD FastFlowLM sources at revision `4bbd15c1e91b1e10bfaa334910257af880f62cb3`. See [upstream runtime license](UPSTREAM-LICENSE.txt). Model files, upstream binaries and generated kernels are excluded.
