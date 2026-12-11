#!/usr/bin/env bash
set -euo pipefail
cd /workspace/independent
until grep -q 'finished exit_code=0' hyper/full-layer-status 2>/dev/null &&
      grep -q 'finished exit_code=0' profiling/hotspots/ba-status 2>/dev/null; do sleep 3; done
C4_ONLY=1 bash run_arm.sh combined-reviewed-repeat combined-reviewed >results/combined-reviewed-repeat-client.log 2>&1
date -u +"%FT%TZ completed fresh C4 repeat"
