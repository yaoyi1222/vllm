#!/usr/bin/env bash
# Run on the instance from the experiment directory. Give each new arm a unique label.
set -euo pipefail
cd /workspace/independent
label=${1:?arm label}
variant=${2:?variant}
[[ "$label" =~ ^[a-z0-9-]+$ ]]
if [[ "$label" == stock-long-repeat && -f profiling/capture-requested && ! -f profiling/capture-done ]]; then
  bash profiling/run_capture.sh >results/profile-client.log 2>&1
  touch profiling/capture-done
fi
exec 8>/tmp/qwen-independent-arm.lock
flock -n 8
if [[ "$label" == combined && -f profiling/hotspots/probe_hc_down.py ]]; then
  if ! flock -w 120 /tmp/qwen-independent-gpu.lock python3 profiling/hotspots/probe_hc_down.py \
      --out profiling/hotspots/hc-down-probe.json >profiling/hotspots/hc-down-probe.log 2>&1; then
    echo "Inspect the HC prefill operator probe log." >&2
  fi
fi
if [[ "$label" == tokenizer && -f attention/tune-requested ]]; then
  # Reserve a bounded standalone kernel-test window between serving processes.
  touch attention/tune-window-open
  for ((j=0; j<90; j++)); do
    [[ -f attention/tune-window-done ]] && break
    sleep 2
  done
  [[ -f attention/tune-window-done ]]
fi
root=$PWD
case "$variant" in
  attention) patches=(attention/attention.patch) ;;
  attention-v2) patches=(attention/attention-v2.patch) ;;
  gdn) patches=(hyper/gdn-mixed-conv.patch) ;;
  tokenizer) patches=(request-path/slow-tokenizer.patch) ;;
  combined) patches=(attention/attention-v2.patch hyper/gdn-mixed-conv.patch request-path/slow-tokenizer.patch) ;;
  combined-reviewed) patches=(attention/attention.patch hyper/gdn-mixed-conv.patch request-path/slow-tokenizer.patch) ;;
  stock) patches=() ;;
  *) exit 2 ;;
esac
installed=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent.parent)')
server=""
applied=()
cleanup() {
  if [[ -n "$server" ]]; then
    kill -TERM -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    flock -w 120 /tmp/qwen-independent-gpu.lock true || return 1
  fi
  for ((j=${#applied[@]}-1; j>=0; j--)); do
    (cd "$installed" && git apply -R --include='vllm/*' "$root/${applied[j]}")
  done
}
trap cleanup EXIT
[[ ! -e "results/$label-c4.json" && ! -e "results/$label-phases.json" ]]
if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then exit 3; fi
for patch in "${patches[@]}"; do
  (cd "$installed" && git apply --check --include='vllm/*' "$root/$patch" && git apply --include='vllm/*' "$root/$patch")
  applied+=("$patch")
done
{
  sha256sum start_server.sh bench.py bench_phases.py agent.jsonl
  for patch in "${patches[@]}"; do sha256sum "$patch"; done
  (cd "$installed" && sha256sum vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py vllm/model_executor/layers/mamba/ops/causal_conv1d.py vllm/v1/engine/detokenizer.py vllm/tokenizers/detokenizer_utils.py)
} >"results/$label-sha256.txt"
extra=()
if [[ "$label" == scheduler-base || "$label" == scheduler-cap2176 ]]; then
  extra=(--enable-logging-iteration-details)
  if [[ "$label" == scheduler-cap2176 ]]; then extra+=(--long-prefill-token-threshold 2176); fi
fi
if [[ "$label" == attention-v2-quality ]]; then
  mkdir -p profiling/v2/traces profiling/v2/frontend-results
  export PYTHONPATH="$root/profiling/frontend:$root${PYTHONPATH:+:$PYTHONPATH}"
  export VLLM_FRONTEND_PROFILE_DIR="$root/profiling/v2/frontend-results"
  extra=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/workspace/independent/profiling/v2/traces","torch_profiler_activities":["CPU","CUDA"],"torch_profiler_with_stack":false,"torch_profiler_use_gzip":true,"torch_profiler_record_shapes":true,"torch_profiler_dump_cuda_time_total":false,"ignore_frontend":true}' --enable-request-id-headers --middleware frontend_profile.RequestProfiler)
fi
setsid bash start_server.sh "${extra[@]}" > "results/$label-server.log" 2>&1 &
server=$!
for ((i=0; i<350; i++)); do
  if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
  kill -0 "$server" || { tail -20 "results/$label-server.log" >&2; exit 1; }
  sleep 3
done
curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null
bash measure.sh "$label"
