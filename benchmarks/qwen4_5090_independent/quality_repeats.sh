#!/usr/bin/env bash
set -euo pipefail
label=${1:?arm}
mkdir -p "results/quality-repeats/$label"
for ((i=1; i<=6; i++)); do
  file="results/quality-repeats/$label/trial-$i.json"
  if ! python3 agent_quality.py run --mode golden --out "$file"; then
    python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$file"
  fi
done
