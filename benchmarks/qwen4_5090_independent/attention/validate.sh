#!/usr/bin/env bash
# Start with flock -x /tmp/qwen-independent-gpu.lock bash validate.sh
set -u
cd /workspace/independent/attention || exit 1
mkdir -p results
export PYTHONUNBUFFERED=1
date -u > results/validation-start.txt
nvidia-smi --query-gpu=name,memory.used,clocks.gr,power.draw,temperature.gpu --format=csv > results/validation-gpu.csv
python3 bench_attention.py variants --names stock,candidate --cold-l2 \
    --cases decode1,decode4,decode8,short,cold,early,mid,late,wide,mixed \
    --samples 24 --output results/cold.json > results/cold.log 2>&1
bench_status=$?
PYTHONPATH=/workspace/independent/test-deps python3 run_kernel_tests.py test-src variants/qsa_candidate.py \
    > results/pytest.log 2>&1
test_status=$?
date -u > results/validation-end.txt
printf 'benchmark %s\npytest %s\n' "$bench_status" "$test_status" > results/validation-status.txt
cat results/validation-status.txt
tail -3 results/pytest.log
exit $((bench_status != 0 || test_status != 0))
