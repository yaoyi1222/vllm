#!/usr/bin/env bash
set -euo pipefail
cd /workspace/independent
root=$PWD
exec 8>/tmp/qwen-independent-arm.lock
flock -w 60 8
installed=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')
(cd "$installed" && sha256sum --check "$root/profiling/stock.sha256") >profiling/stock-check.log
export PYTHONPATH="$root/profiling/frontend:$root${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_FRONTEND_PROFILE_DIR="$root/profiling/frontend-results"
mkdir -p profiling/traces profiling/proton profiling/frontend-results
server=''
stop_server() {
  if [[ -n "$server" ]]; then
    kill -TERM -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=''
    flock -w 120 /tmp/qwen-independent-gpu.lock true
  fi
}
trap stop_server EXIT
start() {
  local label=$1
  shift
  setsid bash start_server.sh "$@" >"profiling/$label-server.log" 2>&1 &
  server=$!
  for ((i=0; i<360; i++)); do
    if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then return; fi
    kill -0 "$server" || { tail -30 "profiling/$label-server.log"; return 1; }
    sleep 3
  done
  return 1
}
if ! python3 -c 'import json,sys; sys.exit(not json.load(open("profiling/full-requests.json")).get("complete"))' 2>/dev/null; then
  until [[ -s profiling/frontend/frontend_profile.py ]]; do sleep 2; done
  start torch --profiler-config '{"profiler":"torch","torch_profiler_dir":"/workspace/independent/profiling/traces","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":false,"torch_profiler_use_gzip":true,"torch_profiler_record_shapes":true,"torch_profiler_dump_cuda_time_total":false,"ignore_frontend":true}' \
    --enable-request-id-headers --middleware frontend_profile.RequestProfiler
  python3 -u profiling/capture_requests.py --traces profiling/traces --out profiling/full-requests.json
  stop_server
fi
start proton --profiler-config '{"profiler":"proton","proton_profiler_dir":"/workspace/independent/profiling/proton","proton_context":"python","proton_data":"tree","proton_backend":"cupti","proton_graph_attribution":true,"proton_output_format":"hatchet"}'
python3 -u profiling/capture_requests.py --mode proton --traces profiling/proton --out profiling/proton-requests.json
