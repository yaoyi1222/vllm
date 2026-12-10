# Replaying coding-agent traffic on one RTX 5090

The server uses the public community checkpoint `local-inference-lab/Qwen4-35B-A3B-NVFP4` at revision `ec22828e5c35e505b43c195133deb49a97e1c851`. The reference image is the amd64 vLLM nightly built from `a7969e711d0c399ab6e652d833873969d54ad5e4`, with image digest `sha256:3dc0e930309e7a7806f4616a2d147666ad51fa4c41bb3c56e8a25a9dc8b9e26d`. Measurements were taken locally on a single 32,607 MiB RTX 5090 with driver 595.99.02, Python 3.14.11, PyTorch 2.14.0+cu132 and FlashInfer 0.7.6.post1. [Model revision](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/ec22828e5c35e505b43c195133deb49a97e1c851)

## Workloads

UW SyFI's TraceLab v0.0.2 records coding sessions from Claude Code and Codex. It publishes token counts, prefix lengths, tool activity and timestamps. The input text here is synthetic test code tokenized to match the logged lengths. Each session preserves its adjacent prefix lengths, real output budgets and tool-result ordering. The replay skips tool and human think time and lets each session issue its next request after its previous request completes. This measures serving performance. The original agents' answers and task success are unavailable in the public records. [TraceLab v0.0.2, CC BY 4.0](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2)

| File | Sessions | Requests | Input tokens | Output tokens | Reconstructed prefix tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `traces/agent.jsonl` | 6 | 18 | 1,073,268 | 4,606 | 687,954 |
| `traces-steady/agent.jsonl` | 2 | 26 | 2,487,793 | 9,682 | 2,283,447 |

The main workload uses one cold request followed by two agent turns in each session. The six windows span both providers and three context bands. The second workload uses two 13-turn tool loops. Both selectors use fixed hashes over eligible windows. The manifests include the selection rules and source counts. The performance numbers apply to these slices.

## Independently reproduced deployment rates

Each number below is the median of three complete replays on the same RTX 5090. The throughput deployment was started from its portable recipe and the balanced deployment was measured in a separate, reverse-order repetition. Source checksums on the later stock control match the reference wheel. Performance of the unmodified server changed over time, so both stock controls are shown.

| Output tokens/s including prefill and queueing | Initial stock | Later stock | Independent optimized run | Ratio to later stock |
| --- | ---: | ---: | ---: | ---: |
| Main workload, C1, balanced deployment | 87.48 | 96.68 | 139.49 | 1.44× |
| Main workload, C4, throughput deployment | 100.15 | 137.18 | 201.59 | 1.47× |
| Sustained tool loops, C1, balanced deployment | 131.34 | 140.21 | 189.69 | 1.35× |

The C4 run reached 2.013× the initial stock result. A narrower diagnostic uses every turn whose recorded reuse target was positive and whose measured hits were zero in all three initial stock repetitions. Two turns met these criteria. Their 367 total output tokens divided by their aggregate request time gave 34.17 output tokens/s on initial stock, 45.33 on later stock and 168.93 on the balanced deployment.

The archives contain the recipe, source patch, launcher, vLLM license and instructions. Both were used to start the pinned checkpoint on the experiment GPU. [Balanced deployment](deploy/balanced.tar.gz) · [C4 throughput deployment](deploy/throughput.tar.gz)

## Commands

Extract the byte-for-byte experiment scripts from `reproducer.tar.gz` into a working directory inside the stated GPU image, with enough host memory for offloaded PLE tables. The model snapshot requires roughly 34 GB on disk. These commands use public files. Point `MODEL_DIR` to the local snapshot if it has already been downloaded.

```sh
tar -xzf reproducer.tar.gz
export MODEL_DIR=/workspace/qwen4bench/model
hf download local-inference-lab/Qwen4-35B-A3B-NVFP4 \
  --revision ec22828e5c35e505b43c195133deb49a97e1c851 --local-dir "$MODEL_DIR"
curl -fsSL --retry 3 -o /tmp/tracelab-v002.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.2/syfi_coding_trace.jsonl.gz
python3 prepare_tracelab.py /tmp/tracelab-v002.jsonl.gz \
  "$MODEL_DIR/tokenizer-compat/tokenizer.json" traces
python3 traces-steady/select_steady.py /tmp/tracelab-v002.jsonl.gz \
  "$MODEL_DIR/tokenizer-compat/tokenizer.json"
bash start_server.sh
```

In another shell on the same GPU machine, run the client against the loopback server.

```sh
python3 bench.py run --trace traces/agent.jsonl --workload-kind tracelab-shapes \
  --concurrency 1 --rounds 3 --out baseline-c1.json
python3 bench.py run --trace traces/agent.jsonl --workload-kind tracelab-shapes \
  --concurrency 4 --rounds 3 --out baseline-c4.json
```

Repeat against the candidate in the same image on the same GPU. Keep the workload, sampling, caching, server concurrency limit, context ceiling, warmups and GPU settings matched. Each measured repetition uses a fresh cache namespace and retains cache entries across turns within that repetition. Prefix reuse, actual output length, arrival time of each emitted chunk and complete request duration are recorded. For each repetition, divide all successful generated tokens by total replay wall time, including prefill and queuing. Compare the median of at least three complete repetitions.

```sh
python3 bench.py compare baseline-c1.json candidate-c1.json --out comparison-c1.json
```

The study also measures operator numerics and timings separately. Kernel times in microseconds, model decode tokens/s and end-to-end output tokens/s have different denominators. Stock repeated greedy runs can produce different continuations on this checkpoint; the reports retain output hashes and per-turn counts to expose that variation.

## Change attribution

- `retained` changes the stock server's `--prefix-cache-retention-interval` to `None`.
- `fallback-73145` applies Michel Pavlukhin's original fallback checkpoint. `chunk-fallback` adds one earlier checkpoint at a naturally reached prefill chunk boundary. The two patches and the CPU replay are in the archive. [Community PR #73145](https://github.com/vllm-project/vllm/pull/73145)
- `community-head` applies Junda Chen's sampler warmup change, which brings the output projection into FlashInfer autotuning. `bounded-head` additionally limits the sampler's tuning geometries to the reachable row budget. [Community PR #67682](https://github.com/vllm-project/vllm/pull/67682)
- `combined` applies the two community patches with both follow-ups. `dense-tuned` combines the bounded sampler warmup with dense prefix-state retention.
- `ple-only`, `qsa-only`, `shared-only` and `mixed-only` identify separate experimental code paths. Comparisons with small operators and runtime flags are reported even when the full agent workload shows little benefit.

`rounds.csv` contains the wall time and output count for each measured repetition. `requests.csv` contains the individual request timings and output digests. A run named `baseline-repeat` uses the original configuration on the same device at a later time. A `screen-` run contains an exploratory repetition; the repeat count in the table distinguishes screening from three-round validation. Results for a 13-turn workload use the `steady` name.

For a kernel-only comparison stop the server first, then run the measurement on the same idle GPU. The output head uses actual weights, block scales and vocabulary size from the pinned snapshot.

```sh
python3 head-perf/benchmark_head.py --model-dir "$MODEL_DIR" --cases head --out head-ab.json
python3 head-perf/benchmark_head_tune.py --model-dir "$MODEL_DIR" --out head-tune-ab.json
```
