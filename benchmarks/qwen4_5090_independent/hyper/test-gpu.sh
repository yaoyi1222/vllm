#!/usr/bin/env bash
# Run inside the vLLM CUDA development environment with the patch installed.
set -euo pipefail
cd "${1:?pass the path to the patched vLLM checkout}"
py=${VLLM_PYTHON:-python3}
"$py" -m pytest -q \
  tests/kernels/mamba/test_gdn_fused_mtp.py \
  -k 'fused_prefill_conv_matches_stock or gdn_prefill_conv_kernel_matches_stock'
"$py" -m pytest -q \
  tests/kernels/mamba/test_gdn_forward_core_split.py \
  -k 'forward_core_split_matches_unified and flashinfer'
