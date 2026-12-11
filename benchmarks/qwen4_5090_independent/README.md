# Independent Qwen4 optimizations on RTX 5090

Each code branch has exactly one parent, upstream vLLM `a7969e711d0c399ab6e652d833873969d54ad5e4`. This branch stores benchmark inputs, scripts and measurements for the fork draft PRs. The runtime branches can be applied directly to their common upstream parent. The [complete per-operation profile](profiling/README.md) reports GPU kernels, CUDA APIs, CPU operations and stage accounting.

The checkpoint is `local-inference-lab/Qwen4-35B-A3B-NVFP4` at `ec22828e5c35e505b43c195133deb49a97e1c851`. The NVIDIA RTX 5090 reports 32,607 MiB, driver 595.91.07 and a 450 W power cap. The image is `vllm/vllm-openai@sha256:3dc0e930309e7a7806f4616a2d147666ad51fa4c41bb3c56e8a25a9dc8b9e26d`. It contains vLLM `0.35.0rc1.dev714+ga7969e711`, PyTorch `2.14.0+cu132`, Transformers `5.27.0` and FlashInfer `0.7.6.post1`.

## Serving results

With the three submitted runtime PRs together, the first fresh service achieved 130.73 output tokens/s at C4 and the independent restart achieved 125.11. The opening and closing stock medians were 124.92 and 124.81. The two combined changes versus the closing control were +4.74% and +0.24%. This workload did not establish a repeatable 5% whole-service throughput gain. The three individually applied PRs achieved 121.71 (QSA value MMA), 124.51 (mixed GDN convolution) and 123.97 (slow detokenization). All values are medians of three complete six-session replays. [Every measured round](results/serving-summary.json)

The independent low-budget GDN startup patch reduced cold launch to the first token from 211.75 to 144.03 seconds on the 13,365-token first agent request. The wider experimental attention tile, tested separately from the submitted QSA PR, reduced the time of the actual QSA prefill calls from 568.06 to 466.61 ms on a 103,752-token request. The complete cold input-rate A/B/A was 25,773 / 24,954 / 26,193 input tokens/s. The submitted QSA branch retains the original 32-token grouping. [Startup A/B/B/A](warmup/cold-summary.json) · [Real QSA calls](profiling/v2/matched-qsa.json) · [Independent PRs and patches](pr-index.json)

## Agent workload

The trace follows six sampled Claude Code and Codex sessions from UW SyFI TraceLab v0.0.2. Each session preserves three consecutive input lengths, output budgets and prefix lengths from the public records. Text and token IDs were reconstructed from synthetic code fragments. The 18 calls contain 1,073,268 input tokens and generate 4,606 output tokens per replay. Greedy decoding uses ordinary next-token prediction, prefix caching and a fresh cache namespace per round. Output TPS includes prefill, scheduling and decode. The service listens on localhost. A separate two-task quality check supplies fixed tool results and grades the model's final repair and its boundary examples. [Data release, CC BY 4.0](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2) · [Sampling and SHA-256](manifest.json)

Place this directory's files in `/workspace/independent` inside the specified image. Download the specified Hugging Face snapshot to `model/`. Unpack the trace from `request-path/replay-data.tar.gz` in the working directory. The SHA-256 of `agent.jsonl` is `35351310282fe98d51049cfccbcfd7407f16241265037b33a4068a29308628e1`. The archive also contains previously generated output IDs used for a deterministic frontend CPU replay.

```sh
tar -xzf request-path/replay-data.tar.gz agent.jsonl recorded.json
mkdir -p results
bash run_arm.sh first-stock stock
bash run_arm.sh only-qsa attention
bash run_arm.sh only-conv gdn
bash run_arm.sh only-detokenizer tokenizer
bash run_arm.sh second-stock stock
bash run_arm.sh all-three combined-reviewed
```

Each candidate server loads one change and restores the source after it exits. Each serving arm runs the same four-concurrent-session replay, cold and mixed first-token diagnostics and two fixed-tool-response tasks. The separate serial-session replay measures interactive agent throughput. The first historical control in this dataset measured four concurrent sessions and phases. The closing control includes serial and concurrent replays. The phase diagnostic sends a 34,136-token context while three other streams are decoding and verifies overlap from token timestamps.

## Local measurements

- `attention/` contains the CUDA event benchmark, paired cold-L2 samples, emitted PTX and reference tests of the NVFP4 QSA operator.
- `hyper/` contains the ordinary decode plus prefill GDN convolution benchmark, full state and output checks and model-path tests.
- `request-path/` contains CPU replays of both incremental detokenization and the production output processor plus completion SSE serialization. The inputs are fixed emitted token IDs.
- `warmup/` contains the FlashInfer GDN warmup patch and a launch-to-first-token harness. Each run receives an independent GDN-cold cache with the same non-GDN seed files. It verifies the source module SHA before launch and records compiled objects at readiness and after the first agent-shaped request.

Per-round records and full-stream agreement are available in `results/`. The benchmark used one physical GPU, a fixed scheduler token budget and identical weights in every serving arm. Results for the individual operators, frontend, startup latency and end-to-end inference have distinct units. The raw HTTP replay files in this evidence branch omit the host's GPU UUID.
