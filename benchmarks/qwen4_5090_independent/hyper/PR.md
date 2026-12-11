# [Perf][GDN] Use fused convolution on the prefill portion of mixed SM120 batches

## Purpose

When several agent sessions share a GPU, a long tool response can start prefill while other sessions are decoding. The Qwen GDN layer already separates the two groups for recurrent attention. Its convolution still handles them together and materializes the projected QKV tensor before a second kernel reads it to prepare the prefill. For the 35B model, 4,096 prefill tokens occupy 64 MiB in that intermediate per GDN layer. The checkpoint has 30 GDN layers.

## Changes

Use the metadata builder's existing decode count, rebased prefill offsets, initial-state mask and cache slots. Limit the original Triton convolution to the first chunks in its plan, one per leading decode request. This preserves each request's initial-state mask, including a one-token input whose assigned slot still contains an older request's data. Run the fused CUDA convolution and post-convolution preparation for the prefill tail. Keep the original projected inputs available to the checkpoint exporter.

The new mixed-batch dispatch covers SM120 with at least 256 actual prefill tokens and eligible BF16 width-four convolutions. It uses the existing kernel introduced for pure prefill. The mixed-batch selection and state handling are the changes in this patch. [Existing fused kernel](https://github.com/vllm-project/vllm/pull/69135) · [Official baseline](https://github.com/vllm-project/vllm/blob/a7969e711d0c399ab6e652d833873969d54ad5e4/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)

One active request cannot create this mixture. A multi-session replay can trigger it when at least one request is decoding while another starts or resumes a long prefill. Aggregate serving throughput also includes decode-only steps, pure prefills, MoE computation and the other operators in the model's 40 decoder layers.

The neighboring GDN proposals cover speculative-prefix MTP decode and the block ordering used by the Triton prefill kernels. This patch uses the standard one-token decode and prefill slices. The source and test patch also applies cleanly to upstream main `b94097132064`. [Speculative-prefix work](https://github.com/vllm-project/vllm/pull/71075) · [Triton grid work](https://github.com/vllm-project/vllm/pull/66946)

## RTX 5090 operator measurements

Baseline and candidate ran on the same RTX 5090 using vLLM `0.35.0rc1.dev714+ga7969e711`. The benchmark constructs the production-shaped, row-strided QKVZ and BA inputs, supplies scheduler metadata and times both CUDA graphs in alternating order. Each median uses 17 samples of 32 replays. The input lengths below are controlled operator workloads.

| Single-token decodes | Prefill tokens by request | Baseline µs | Candidate µs | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 256 | 8.33 | 8.34 | 1.00× |
| 3 | 1,024 | 20.62 | 12.45 | 1.66× |
| 1 | 2,176 | 49.08 | 23.23 | 2.11× |
| 3 | 3,264 | 122.18 | 47.35 | 2.58× |
| 3 | 4,093 | 171.41 | 86.97 | 1.97× |
| 3 | 4,096 | 173.21 | 82.69 | 2.09× |
| 1 | 8,192 | 363.41 | 193.06 | 1.88× |
| 2 | 1,536 + 257 | 33.83 | 18.87 | 1.79× |
| 2 | 4,096 + 17 | 174.57 | 84.51 | 2.07× |

For three decodes plus 4,093 prefill tokens, the interquartile ranges were 171.31–171.68 µs for stock and 86.73–87.18 µs for the candidate. This shape fits the 4,096-token serving budget exactly.

The exploratory 8- and 64-token prefill tails measured 0.991× and 0.754×. The dispatch threshold leaves those sizes on the baseline path. Decode convolution outputs and every cache slot were bit-identical across all eleven shapes, including mixed batches with stale history in the first decode slot. The largest prefill differences were 0.00390625 for Q, 0.0048828125 for K and 0.0625 for V. Each output met the existing upstream tolerance. [Raw samples](final-bench.json) · [Benchmark](benchmark.py)

The fork review branch is `perf/sm120-prefill-conv-in-mixed-batches`, commit `053b2c36b79d`. The bundle requires the official baseline as its sole prerequisite. Ruff 0.17.2 passes lint and format. The Linux-targeted full-repo ty 1.1.0 check passes with the upstream hook dependencies and Python 3.11 type definitions. On macOS, the standard pre-commit run reports the same 27 ty diagnostics on the baseline and candidate. The remaining applicable hooks pass. [Patch](gdn-mixed-conv.patch) · [Git bundle](gdn-mixed-conv.bundle)

On the rented RTX 5090, 18 focused upstream pytest cases passed in 127.49 seconds. They cover mixed, pure and MTP-adjacent prefill, the width-four CUDA kernel reference, live and fresh request slots, and full FlashInfer layer output and state comparisons. [Pytest output](layer-pytest.log) · [Test commands](test-gpu.sh)

The additional `_forward_core` benchmark runs both official source modules and the patched modules in separate processes, in A/B/B/A order. It loads the target checkpoint's first GDN layer convolution weights, A_log and dt_bias. The 16 key heads, 32 value heads and 128-wide heads read seeded, row-strided projected inputs. Each timed call starts from the same restored BF16 convolution and recurrent states. Input projection, output projection, outer gated normalization and prefix checkpoint export lie outside the measured region. [Core benchmark](benchmark_core.py)

## Agent serving measurements

In the complete six-session TraceLab shape replay at concurrency four, the initial stock control measured 121.76, 124.92 and 131.41 output tokens/s. The independent GDN arm measured 135.91, 124.51 and 124.51 tokens/s. The median changed from 124.92 to 124.51 tokens/s (−0.33%). The benchmark includes prefill, scheduling and sequential turns within each session. [Stock replay](../results/stock-c4.json) · [GDN replay](../results/gdn-c4.json)

The repeated stock control measured 123.75, 124.81 and 134.72 output tokens/s, a median of 124.81. Relative to this control the GDN change was −0.24%. [Repeated stock replay](../results/stock-repeat-c4.json)

In a separate five-run server test, a 34k-token tool context arrived after three other streams had started decoding. All three remained active through the foreground request's first token. Median time to first token was 1,333.53 ms in the initial stock control, 1,342.85 ms in the GDN arm and 1,356.99 ms on repeated stock. The GDN latency was 0.70% higher than the initial control and 1.04% lower than repeated stock. These serving comparisons establish no 5% end-to-end gain. [Stock mixed-arrival test](../results/stock-phases.json) · [GDN mixed-arrival test](../results/gdn-phases.json) · [Repeated stock mixed-arrival test](../results/stock-repeat-phases.json)

## Reproduction

Apply the patch to `a7969e711d0c399ab6e652d833873969d54ad5e4`. In the corresponding CUDA image, run the operator benchmark and the focused model-path tests.

```sh
python benchmark.py --out final-bench.json --cases 1:8 3:64 1:256 3:1024 \
  1:2176 3:3264 3:4093 3:4096 1:8192 2:1536,257 2:4096,17
python -m pytest -q tests/kernels/mamba/test_gdn_fused_mtp.py \
  -k 'fused_prefill_conv_matches_stock'
python -m pytest -q tests/kernels/mamba/test_gdn_forward_core_split.py \
  -k 'forward_core_split_matches_unified and flashinfer'
```
