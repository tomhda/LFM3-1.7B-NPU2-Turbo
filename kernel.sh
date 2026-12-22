#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work="$PWD/build17"
src="$work/flm-dev-kit/FLM_Xclbin/MM/host7_mt_variant_bias"
test -f "$src/Makefile"
test ! -e "$work/mm128.xclbin"
temp="$(mktemp -d)"
cp -r "$src/." "$temp/"
make -C "$temp" bitstream MODEL_TYPE=GENERIC m=32
cp "$temp/build/xclbins/mm_bf16_accf32.xclbin" "$work/mm128.xclbin"
echo "Build directory: $temp"
