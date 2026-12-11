# Qwen4 慢速 tokenizer 的流式输出 CPU 开销

上游基线为 `a7969e711d0c399ab6e652d833873969d54ad5e4`。独立提交 `556a5b1877fdca7c18c5d1e4deca02f23736d882` 修改 `SlowIncrementalDetokenizer`，在请求开始时准备新增 token 和特殊 token 的查找表，每步解码都复用它们。提交的唯一父节点是该基线。`slow-tokenizer.patch` 在官方 main `b94097132064dde40977bb3fd8d4dc211c30f623` 上通过了 `git apply --check`。

## 5090 实例上的 CPU 复测

AMD EPYC 7542，Python 3.14.11，CPU 49 单核绑定，固定 vLLM 容器镜像 `vllm/vllm-openai@sha256:3dc0e930309e7a7806f4616a2d147666ad51fa4c41bb3c56e8a25a9dc8b9e26d`。模型 tokenizer 快照版本为 `ec22828e5c35e505b43c195133deb49a97e1c851`。采用 TraceLab 真实 coding-agent 请求长度和前缀复用关系重建的 18 个输入，输出取自同一模型上轮实际生成的 4,606 个 token。每个进程预热一次，表中采用该进程所有测次的中位线程 CPU 毫秒数。降幅对 stock 与 patched 各自的两次阶段中位数取平均。

| 计时区间 | Stock A1 | Patched B1 | Patched B2 | Stock A2 | CPU 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 创建 detokenizer、逐 token 更新、取流式文本 | 58.02 | 42.50 | 46.16 | 57.97 | 23.56% |
| EngineCoreOutput 到普通 completion SSE 帧 | 118.40 | 102.05 | 100.03 | 118.71 | 14.77% |
| 同一路径，同时返回 token IDs 和首帧的完整输入 IDs | 238.26 | 218.63 | 216.24 | 238.43 | 8.77% |

第一组每阶段 13 次，后两组每阶段各 9 次。两套计时均从重放已生成的 4,606 个输出 token 开始。SSE 计时包括输出处理、每请求队列和 vLLM 的 SSE 序列化。GPU 前向、HTTP 传输、请求处理及客户端解析在计时区间以外。独立 HTTP 吞吐请使用同一目录上一级的服务实验记录。

前后两组逐 token 文本分块一致。两种模式各自的全部 SSE 帧逐字节一致。`get_added_vocab` 在 4,606 个生成步中由 13,818 次下降到 18 次。补充的 128 项原生 tokenizer 对照覆盖跨 token/跨 prompt 的 UTF-8、连续特殊标记、普通字面量、越界 ID、EOS、停止字符串及批量 token 更新。定向 pytest 运行了四项新增参数化回归和四项已有用例，八项通过。

## 复现

解压 `replay-data.tar.gz` 即可得到本次 18 个输入和第一轮已生成输出。它保留测试使用的字段。原始记录是相邻上轮实验的 `results/baseline-repeat-c4.json`，SHA-256 为 `5dd23ae8f94b62b415554129699863b5ee4b859c9c1ecc506830b9ae8e472f9c`。脚本校验每个 prompt 的完整输入 token 哈希、输出 token 数、重放的文本和帧指纹。归档 SHA-256 为 `a3b01c49474b9ba784b80749b344d9f2d2b850601fbdd69c5a8756f1b0e89047`。

在上述镜像中，从本目录运行下列命令。将 `MODEL_DIR` 指向固定快照中的 tokenizer 目录，包含 `config.json`、`tiktoken.model`、`tokenizer_config.json`、`encoding_qwen4.py` 和 `tokenization_qwen4.py`。核心脚本只需要这五个模型文件。每个对照组准备相同 vLLM 安装，一组用基线，另一组应用补丁的两个生产源文件。实例可以选择一个实际允许绑定的 CPU。

```bash
mkdir -p replay
tar -xzf replay-data.tar.gz -C replay
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
args=(--model "$MODEL_DIR" --trace replay/agent.jsonl --results replay/recorded.json)
taskset -c 49 python3 bench_detokenizer.py "${args[@]}" --variant "$LABEL" \
  --repeats 13 --out "cpu-$LABEL.json"
taskset -c 49 python3 bench_stream.py "${args[@]}" --variant "$LABEL" \
  --repeats 9 --out "stream-$LABEL.json"
taskset -c 49 python3 verify_native.py --model "$MODEL_DIR" --out "verify-$LABEL.json"
```

`LABEL` 依次使用 `stock-A1`、`patched-B1`、`patched-B2`、`stock-A2`。原始计时保存在同名 JSON 中。`pytest.log` 包含测试结果。以下命令在包含此改动的源码树中执行新增回归。

```bash
python3 -m pytest -q tests/tokenizers_/test_detokenize.py -k prepares_added_tokens_once
```

## 与社区工作的关系

社区已有工作分别优化了单次窗口内的转换、DeepSeek tokenizer 的词表大小计算、流式返回的后缀 token ID 拷贝及 logprobs 的单 token 文本缓存。本次改动处理通用慢速 detokenizer 对固定词表的重复准备，代码从已合并基线直接开发。[PR #20413](https://github.com/vllm-project/vllm/pull/20413) · [PR #30351](https://github.com/vllm-project/vllm/pull/30351) · [PR #56838](https://github.com/vllm-project/vllm/pull/56838) · [PR #72880](https://github.com/vllm-project/vllm/pull/72880)
