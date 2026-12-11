# Complete per-operation profiling

The stock RTX 5090 service replayed 18 requests serially and the same 18 requests at concurrency four. Each cohort consumed 1,073,268 input tokens, hit 505,920 cached tokens and generated 4,606 tokens. Kineto ran from before the request until after the final SSE. For C4 it recorded one continuous window to retain the actual queue, mixed batches and stream overlap. Independent frontend tracking reconciled all 36 responses and 9,212 output tokens.

| Metric | C1 | C4 |
| --- | ---: | ---: |
| GPU compute kernel executions | 6,093,163 | 2,796,187 |
| Summed GPU compute kernel time | 51.348 s | 33.441 s |
| Union of GPU busy time, including transfer and memset | 45.506 s | 30.814 s |
| Client wall time under full tracing | 78.505 s | 67.110 s |
| Client wall time in a matched run with collection off | 50.069 s | 42.295 s |
| Prefill / mixed / decode / empty steps | 181 / 0 / 4,588 / 36 | 16 / 164 / 1,920 / 4 |
| Token rows accounted for by worker annotations | 571,936 | 571,936 |

The output head and six body projections account for 34.77% of summed kernel time in C1 and 26.99% in C4. The head alone accounts for 15.95% and 10.23%. The `proton_graph_attribution` call tree traced its symbol to `sample_tokens → compute_sample_logits → compute_logits → _get_logits → _apply_head`. The QSA NVFP4 attention kernel takes 6.42% and 9.61%. The GDN QKVZ input projection alone takes 7.44% and 7.09%. Operator and family percentages overlap when a named operator belongs to that family. [Validated layer mapping](hotspots/workloads.csv)

Full tracing runs slower than ordinary serving. The C4 trace contains a 14.131 s device-idle interval during one GDN host call. The same input shape also occurs in an approximately 227 ms C1 step. Available evidence does not establish the cause of this exceptional pause. Throughput A/B comparisons were timed with collection off. The three 1-token requests matched the control's complete generated ID sequence at both concurrency levels. All eighteen requests matched in input lengths, actual prefix-cache hits and output lengths.

## Tables and reproduction

- [All operations by category and workload](summary/all-operations.csv), [per-phase GPU operations](summary/gpu-by-phase.csv) and [coverage totals](summary/coverage-and-time.json).
- [C1 pooled means and exact percentiles](analysis/full/all-c1-operations.csv), [C4 independent kernel percentiles](c4/gpu-activities.csv), [C4 host self time](c4/host-self.csv) and [per-window token reconciliation](analysis/full/window-reconciliation.csv).
- [Frontend implementation](frontend/frontend_profile.py), [36-request validation](frontend/reports/reconciliation.json) and [low-overhead Prometheus control](frontend/metrics-vast.json).
- [Recording script](run_capture.sh) and [agent replay client](capture_requests.py). The raw datasets included in this branch use reconstructed, public trace shapes. The larger Kineto, Proton and Python function traces are archived with the original experiment.

The counterfactual HC down+inject benchmark uses the real BF16 weights of layer zero. The fused 64×64 tile improves 3,264-row cold-L2 time from 114.69 to 108.54 µs, but is slower on the 1,088-row holdout (45.06 to 65.50 µs). The default serving code is unchanged for this experiment. [All configurations, paired workloads and numerical checks](hotspots/hc-down-probe.json)


A stock scheduler counterfactual changed only the long-prefill token threshold to 2,176. Both arms enabled the same native iteration counters. Multi-prefill steps increased from 2 to 62 while the number of prefill-containing steps increased from 180 to 235. All measured rounds logged the same 571,936 token rows and 505,920 prefix hits. C4 output rate fell from 125.69 to 105.91 tokens/s. The mixed GDN convolution and preparation targeted by the separate code PR account for 1.56% of the original C4 summed kernel time (0.521 of 33.441 seconds). [Stock admission measurements](../results/scheduler-base-admission.json) · [Capped measurements](../results/scheduler-cap2176-admission.json) · [Whole GDN core](../hyper/full-layer.json)
