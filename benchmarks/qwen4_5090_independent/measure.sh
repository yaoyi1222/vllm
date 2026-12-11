#!/usr/bin/env bash
set -euo pipefail
label=${1:?arm label}
if [[ "${SCHEDULER_PROBE:-0}" == 1 ]]; then
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" exec python3 profiling/hotspots/bench_admission.py --label "$label"
fi
if [[ "${QUALITY_ONLY:-0}" == 1 ]]; then
  bash quality_repeats.sh "$label"
  if [[ "$label" == attention-v2-quality ]]; then
    python3 -u profiling/capture_requests.py --mode representative --traces profiling/v2/traces \
      --out profiling/v2/full-requests.json
  fi
  exit 0
fi
if [[ "${LONG_ONLY:-0}" == 1 ]]; then
  python3 bench_long.py --out "results/$label-long.json"
  exec bash quality_repeats.sh "$label"
fi
if [[ "${SKIP_C4:-0}" != 1 ]]; then
  python3 bench.py run --trace agent.jsonl --workload-kind tracelab-shapes \
    --concurrency 4 --rounds 3 --out "results/$label-c4.json"
fi
if [[ "${C4_ONLY:-0}" == 1 ]]; then exit 0; fi
if [[ "${THROUGHPUT_ONLY:-0}" == 1 ]]; then
  exec python3 bench.py run --trace agent.jsonl --workload-kind tracelab-shapes \
    --concurrency 1 --rounds 3 --out "results/$label-c1.json"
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
if [[ "$label" == stock-repeat || "$label" == attention-v2 ]]; then
  python3 bench_long.py --out "results/$label-long.json"
fi
