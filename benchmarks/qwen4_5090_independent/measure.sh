#!/usr/bin/env bash
set -euo pipefail
label=${1:?arm label}
if [[ "${SKIP_C4:-0}" != 1 ]]; then
  python3 bench.py run --trace agent.jsonl --workload-kind tracelab-shapes \
    --concurrency 4 --rounds 3 --out "results/$label-c4.json"
fi
python3 bench_phases.py --trace agent.jsonl --rounds 5 --out "results/$label-phases.json"
if ! python3 agent_quality.py run --mode golden --out "results/$label-quality.json"; then
  # The score is a measured outcome. An incomplete report is a harness error.
  python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "results/$label-quality.json"
fi
if [[ "${SKIP_C1:-0}" != 1 ]]; then
  python3 bench.py run --trace agent.jsonl --workload-kind tracelab-shapes \
    --concurrency 1 --rounds 3 --out "results/$label-c1.json"
fi
