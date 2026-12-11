# C4 长空档发生在 GDN 主机调用内，具体原因仍未证实

2026 年 12 月 11 日 **新加坡时间 15:13:09.120967–15:13:23.251982**（日志为 07:13:09.120967–07:13:23.251982 UTC），Kineto 记录到 14.131015 秒没有 GPU kernel、memcpy 或 memset。C4 第二大的同类空档约 0.104 秒。空档所在步是 `execute_context_1(3573)_generation_0(0)`，整个主机步耗时 14.387 秒。早先同一 EngineCore 进程处理相同请求的同一 3,573 行 C1 步只需 227.469 ms。[边界、调用和请求原始证据](c4-gap-evidence.json) · [时间线](../analysis/full/c4-all_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796973322131642048/gpu-timeline.json)

空档前，FlashInfer GDN 递推执行了 425.761 µs，随后 `store_cache_checkpoints_kernel` 执行了 1.536 µs。空档后首先出现一个约 40.960 µs 的直接复制 kernel。`vllm::qwen_gdn_attention_core` 的主机调用在此前横跨 14.132 秒，输入形状为 `[3573,8192]`、两份 `[3573,32]` 和 `[3573,32,128]`。去掉空档边界各 1 ms 后，Kineto 没有记录任何新的 CUDA runtime/driver、CPU op 或 GPU 事件起点。主机调用的 self wall time 包含未插桩工作和线程未运行的时间。[逐事件核验程序](gap_probe.py)

该主机调用为这一步的第 5 次 GDN core。前四次分别只用了 657、589、582、590 µs。在 C1 同形状同请求的对应步骤，第 5 次是 876 µs。C4 的长调用保存的行跨度为 12,288（QKV）、64（a 和 b），与模型的打包布局吻合。

NVML 在空档内的三个采样点（07:13:10.825、15.826 和 20.827 UTC）均记录 GPU utilization 0%、显存占用 30,948 MiB。07:13:25.828 利用率恢复至 62%。固定显存占用仅能描述 GPU 显存。vLLM 日志在 07:13:08 记录本窗口 profiler 启动，07:13:27 记录引擎统计，期间没有 JIT 或内存告警。JIT monitor 确实在 **07:00:30** 记录过 `store_cache_checkpoints_kernel` 编译，同一进程此前已运行完整未插桩 C4 对照和 C1 采集。[NVML 原始行](c4-gap-nvml.csv) · [服务器日志](../torch-server.log)

在 07:29:50 UTC 审核了可见的 FlashInfer、vLLM、Triton 与 NVIDIA ComputeCache 等编译缓存。07:13:08–07:13:25 UTC 窗口里没有文件 mtime 或 ctime 变化。容器 cgroup 的 low/high/max/oom/oom_kill 事件计数均为 0，主机内核 journal 在容器中不可见。记录没有覆盖该历史时段的 CPU 线程 off-CPU、主缺页、交换、RSS 或宿主机内存压力，无法在主存停顿、运行时内部等待或其他未跟踪的主机活动之间归因。[主机及缓存审计](c4-gap-host-check.json)

| 首组四个请求，按发送顺序 | 同进程关闭 profiler 的 TTFT | C4 采集的 TTFT | 两次独立 stock 三轮共六个值的中位数 |
|---:|---:|---:|---:|
| 13,365 输入 tokens | 0.745 s | 15.198 s | 0.807 s |
| 34,136 | 2.300 s | 16.923 s | 2.367 s |
| 103,752 | 8.286 s | 24.099 s | 7.377 s |
| 23,676 | 3.381 s | 18.143 s | 2.895 s |

四个请求当时均未收到首个 token，因此同一空档进入了它们各自的 TTFT。13,365-token 请求在六轮未插桩 stock 中为 0.562–1.096 秒。这一异常单列于采集时间线；常态 TTFT 和吞吐采用未插桩结果。[同进程对照与采集](../full-requests.json) · [第一组 stock](../../results/stock-c4.json) · [复原 stock](../../results/stock-repeat-c4.json)
