#!/usr/bin/env bash
# Recover the stock installation before running. Each launch receives a new
# FlashInfer cache directory with the same non-GDN seed files.
set -euo pipefail
cd /workspace/independent
for spec in stock-A1 patched-B1 patched-B2 stock-A2 stock-control patched-control; do
  exec 8>/tmp/qwen-independent-arm.lock
  flock -w 90 8
  env_args=()
  if [[ "$spec" == patched-* ]]; then env_args=("PYTHONPATH=$PWD/warmup/patched"); fi
  tokens=13365
  batch=4096
  if [[ "$spec" == *-control ]]; then tokens=8192; batch=8192; fi
  date -u +"%FT%TZ start $spec"
  env "${env_args[@]}" python3 warmup/measure_cold.py --seed warmup/flashinfer-seed \
    --run "warmup/$spec" --expected-variant "${spec%-*}" --trace-prompt agent.jsonl --prompt-tokens "$tokens" \
    -- bash start_server.sh --max-num-batched-tokens "$batch"
  date -u +"%FT%TZ completed $spec"
  flock -u 8
done
