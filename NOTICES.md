# LFM3-1.7B-NPU2-Turbo v0.1.0

Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM). This independent project targets [FastFlowLM v1.0.16](https://github.com/ROCm/FastFlowLM/tree/4bbd15c1e91b1e10bfaa334910257af880f62cb3).

## Windows release

The three files in `payload/` were built from the FastFlowLM developer kit. The [source patch and build scripts](https://github.com/tomhda/LFM3-1.7B-NPU2-Turbo/tree/v0.1.0) adjust prefill tiling, synchronization, memory reuse, host computation and sliding attention. The kernel uses the generic matrix multiplication design with 32 rows per NPU row. No upstream release binary was edited to produce these files.

- `gemm.dll` and `lfm3_npu.dll` use the AMD developer kit. See [UPSTREAM-LICENSE.txt](UPSTREAM-LICENSE.txt).
- `mm.xclbin` is compiled from the kernel sources. Source-specific notices include Apache-2.0 WITH LLVM-exception and MIT. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt), including the notices for aiebu and mlir-aie.
- The installer obtains the original Windows archive separately. Its prebuilt engines and kernels retain the [FastFlowLM NPU Binary License](LICENSE_BINARY.txt). The installer copies the other required binaries unchanged and retains the original notices in `runtime/`.

Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. Kernel sources include copyright (C) 2014–2022 Xilinx, Inc. and (C) 2022–2025 Advanced Micro Devices, Inc.

The [LFM3 model package](https://huggingface.co/FastFlowLM/LFM3-1.7B-NPU2) is downloaded separately and carries its own license.
