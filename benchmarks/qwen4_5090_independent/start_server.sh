#!/usr/bin/env bash
set -euo pipefail

# Keep standalone CUDA kernel timings off the GPU while the server is active.
exec 9>/tmp/qwen-independent-gpu.lock
flock -x 9
model_dir=${MODEL_DIR:-/workspace/independent/model}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
exec vllm serve "$model_dir" \
  --served-model-name local-inference-lab/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code --language-model-only --tensor-parallel-size 1 \
  --quantization modelopt_mixed --engram-config '{"cpu_offload":true,"disk_offload":false}' \
  --max-model-len 147456 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.96 --enable-prefix-caching \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --mamba-ssm-cache-dtype bfloat16 --enable-prompt-tokens-details "$@"
