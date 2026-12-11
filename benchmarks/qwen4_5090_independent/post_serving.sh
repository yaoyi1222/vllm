#!/usr/bin/env bash
set -euo pipefail
cd /workspace/independent
THROUGHPUT_ONLY=1 bash run_arm.sh combined-reviewed combined-reviewed >results/combined-reviewed-client.log 2>&1
QUALITY_ONLY=1 bash run_arm.sh attention-v2-quality attention-v2 >results/attention-v2-quality-repeat.log 2>&1
for scheduler in scheduler-base scheduler-cap2176; do
  SCHEDULER_PROBE=1 bash run_arm.sh "$scheduler" stock >"results/$scheduler-client.log" 2>&1
done
exec bash warmup/run_cold.sh
