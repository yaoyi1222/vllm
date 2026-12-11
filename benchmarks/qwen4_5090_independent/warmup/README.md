# FlashInfer GDN 冷启动

独立分支 `perf/flashinfer-gdn-prefill-warmup-routes` 的提交为 `8399289281f7bcccde39972e45eb4b70493c16ba`，父提交为官方基线 `a7969e711d0c399ab6e652d833873969d54ad5e4`。补丁在官方 main `b94097132064dde40977bb3fd8d4dc211c30f623` 上通过 `git apply --check`。

## 可达的后端调用

实际推理中，当 GDN prefill 后端是 FlashInfer 时，`QwenGatedDeltaNetAttention._forward_core` 对 prefill 行调用 `_forward_flashinfer_prefill`。这个入口总是传入索引状态池，并将当前 batch 的 prefill token 数与 8,192 比较。满足门槛、序列头部并行度较低且没有 checkpoint slots 时，vLLM 才传入 `use_cp="auto"`，并把输出状态写回读取的行。其余 batch 都传 `use_cp=False` 并显式给出写入行。

原始预热先经过通用 `ChunkGatedDeltaRule` 触发一次未索引的 FlashInfer 调用，随后再枚举有索引的状态池调用。在启用 checkpoint 且 token 上限为 4,096 的场景，补丁将 8 种调用减至 3 种，分别覆盖无 checkpoint、含连续 checkpoint、含稀疏 checkpoint slots 的独立写行调用。无 checkpoint 能力的层从 4 种减至 1 种。token 上限达到 8,192 时，保留 CP 尝试及 FlashInfer 内部对普通 kernel 的回退。应用配置时同时查看调度和 worker 两个上限。

## 测试与查重

8 项实机 CPU 回归覆盖启用和关闭 checkpoint、4,096、8,191、8,192 以及显式调度上限增大的组合。测试从 `_warmup_prefill_kernels` 进入，用 CPU 张量记录每项 FlashInfer 参数，核对数量、状态读取、写入、checkpoint 及 slots。已有代码与选项来源包括已合并的状态池更改。社区有关 gate、后端选择及 checkpoint 的其他改动分别处理运行时路径。[状态池合并 PR](https://github.com/vllm-project/vllm/pull/72950) · [gate 处理 PR](https://github.com/vllm-project/vllm/pull/60105) · [后端选择 PR](https://github.com/vllm-project/vllm/pull/63284)

## 同机冷启动测量

先将模型保存在固定本地目录，完成一次服务运行并保留其他后端的 JIT 和 autotune 缓存。将这个已热的 FlashInfer 缓存复制为工作组共用的固定 `flashinfer-seed`。每个测次从同一份快照拷贝所有缓存，跳过 `cached_ops/gdn_delta_rule_dsl_sm120a_cute_dsl` 目录。原机种子为约 5 MB。实测 228 个其他文件进入新缓存目录，FlashInfer 0.7.6.post1 自己报告的 JIT 路径是新目录下 `.cache/flashinfer/0.7.6.post1/120f/cached_ops`。路径验证的子进程未初始化 GPU。[路径校验](prepare-test/measure.json)

在 `/workspace/independent` 中启动各组，确保端口空闲、共享安装中的生产源文件是干净 stock，各次服务器使用相同权重、KV 设置和批容量。A/B/B/A 每组使用独立进程和新目录。补丁组的 Python 包覆盖目录只替换 GDN 源文件。

```bash
python3 warmup/measure_cold.py --seed warmup/flashinfer-seed --run warmup/stock-A1 \
  --expected-variant stock --trace-prompt agent.jsonl --prompt-tokens 13365 \
  -- bash start_server.sh
env PYTHONPATH=/workspace/independent/warmup/patched \
  python3 warmup/measure_cold.py --seed warmup/flashinfer-seed --run warmup/patched-B1 \
  --expected-variant patched --trace-prompt agent.jsonl --prompt-tokens 13365 \
  -- bash start_server.sh
```

脚本核对当前 Python 搜索路径所选 vLLM 包下 GDN 模块的 SHA-256，并保存源码绝对路径、FlashInfer 版本和实际使用的输入 token IDs 哈希。启动后等待 `/health`，随后发送重建的第一条 TraceLab 请求（13,365 输入 token、1 个生成 token），保存及检查流式 token ID、结束原因和使用量。每组的 `measure.json` 记录从进程启动至权重加载日志、服务就绪和首个生成 token 的时间。它也记录就绪到首个 token 的延迟、首请求 TTFT 及请求前后出现的 GDN 编译对象。编译日志保存在 `server.log`。时间单位为秒，以进程的单调时钟计时。各组应核对首 token 一致、可达普通 kernel 完成预热、首请求没有补编译。只有同机 A/B 实测后才能给出服务启动时间和用户到达后等待时间的收益。

8,192-token 阈值对照在同一条 trace 上使用 `--trace-prompt agent.jsonl --prompt-tokens 8192 -- bash start_server.sh --max-num-batched-tokens 8192`，从低并行度的单序列运行可达的 CP 路径，并检查首请求后对象列表。稳定生成吞吐单独记录。


## RTX 5090 整服务结果

其他 FlashInfer 缓存、模型文件和启动参数一致，每次仅重建 GDN 编译缓存。A/B/B/A 四次的“进程启动到第一粒 token”依次为 211.73、144.03、144.02、211.77 秒，节省 67.72 秒（31.98%）。健康就绪时已有的 GDN 编译对象由 12 变为 3，真实 13,365-token 首请求没有补编译。就绪后的 HTTP TTFT 为 0.463 / 0.472 秒。四次首 token ID 为 198、561、198、198。

预算 8,192 的单对正控制保留 CP 路径。原版与候选分别为 220.16 / 208.93 秒，12 / 10 个对象，首请求同样未增加新 GDN 对象。启动测量覆盖本地已存在的权重，下载时间另计。[六次完整结果](cold-summary.json)
