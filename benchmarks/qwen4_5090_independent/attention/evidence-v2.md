# Wider value-product tiles for unsplit SM120 QSA

The first independent patch placed eight query heads on the eight-column side of the value product. On the RTX 5090 this cut the number of static matrix instructions in the 32-token loop from 32 to 24. A second experiment measured how many selected tokens that loop should process per iteration.

The final implementation keeps four warps per block. Once the existing split-K target reaches one, it doubles the SM120 tile from 32 to 64 tokens for the eight-head group, provided at least 64 selection columns are available. The shorter loop can amortize loads, online softmax bookkeeping and address calculations over more values. Split batches keep their original tile width. The runtime and warmup compute launch geometry with the same helper. [Complete runtime patch](attention-v2.patch) · [PR patch with tests](pr-v2.patch)

## Selection and holdout

The predeclared rule selected the candidate with the strongest worst-case paired speedup over the first patch across two training inputs, each measured under both warm and cold L2. Candidate tiles were 32 or 64 tokens with 2, 4 or 8 warps. The training inputs had 1,088 query rows after 4,352 tokens and 2,176 rows after 65,280 tokens. Each combination had ten timing pairs. Widening to 64 tokens at the existing four warps won all four conditions. Its smallest paired ratio over the first patch was 1.156×. [Selection script](tune.py) · [Training and holdout events](results/tune.json)

On two held-out shapes which had never been timed during the prior study, the selected configuration gave the following cold-L2 results over 18 pairs. Each arm's time column is its median. The last column reports the median of individual stock/candidate ratios.

| Query shape | Official stock (µs) | First patch (µs) | 64-token tile (µs) | Paired speedup vs stock |
| --- | ---: | ---: | ---: | ---: |
| 4,096 rows, 8,704 prior tokens | 2,269.71 | 2,124.80 | 1,839.65 | 1.234× |
| 1,728 rows over 3 requests, about 93,024 prior tokens each | 1,024.00 | 965.63 | 827.90 | 1.237× |

Warm-L2 speedups at those shapes were 1.229× and 1.235×. Additional 136k-prefix and mixed prefill cases produced 1.223–1.225×. A global 64-token tile made four-row and eight-row decode slower. The final implementation selects the wider tile only after the existing row grid makes split-K unnecessary.

Changing the tile width changes softmax reduction grouping. Across the wide prefill holdouts, maximum absolute BF16 output differences from stock were 0.00098–0.00195, with RMS around 0.0000093–0.0000096. The original 32-token value transpose produced identical output to stock in its earlier tests.

## Validation of the committed implementation

All measurements in the following table use the complete standalone patch and the unmodified official module. Each shape received 20 alternating pairs after a 192 MiB cache eviction per operation. The RTX 5090 exposed 170 SMs. At 127 query rows the existing heuristic chose two splits and the patch kept the 32-token tile. At 128 rows the grid became single-split and the patch selected 64. [Raw timing and error samples](results/v2.json) · [Kernel output](results/v2.log) · [Generated PTX](results/v2-ptx.tgz)

| Query rows and context | Stock (µs) | Standalone patch (µs) | Paired speedup [Q1, Q3] |
| --- | ---: | ---: | ---: |
| 127 rows, immediately below threshold | 86.03 | 77.82 | 1.105× [1.105, 1.131] |
| 128 rows, at threshold | 116.74 | 94.21 | 1.239× [1.224, 1.239] |
| 129 rows, above threshold | 116.70 | 94.21 | 1.239× [1.218, 1.239] |
| 1,088 rows from an empty context | 194.56 | 164.40 | 1.186× [1.173, 1.188] |
| 1,088 rows after 4,352 tokens | 610.99 | 497.66 | 1.228× [1.226, 1.231] |
| 1,088 rows after 34,816 tokens | 616.45 | 502.61 | 1.225× [1.223, 1.229] |
| 1,088 rows after 136,000 tokens | 635.41 | 519.17 | 1.224× [1.222, 1.226] |
| 4,096 rows after 8,704 tokens | 2,273.62 | 1,840.13 | 1.235× [1.235, 1.237] |
| 1,728 rows over three requests | 1,021.94 | 825.34 | 1.237× [1.236, 1.240] |
| 513 mixed query rows | 342.02 | 278.85 | 1.223× [1.221, 1.228] |
| Decode one row | 10.24 | 10.24 | 1.000× [0.997, 1.000] |
| Decode four rows | 16.35 | 14.34 | 1.054× [1.000, 1.143] |
| Decode eight rows | 22.50 | 18.43 | 1.111× [1.109, 1.221] |

The largest absolute difference in these 13 cases was 0.005859375 for the 1,088 rows starting from an empty context (RMS 0.00002728). Decode, the 127-row split case, the 32-query-head fallback and a short selection all matched stock bit for bit. The real warmup successfully compiled split counts 1, 2, 4, 8, 16, 32 and 64. The saved PTX metadata includes register counts for the launched kernels; Triton omits this information on unlaunched warmup-only objects.

The official GPU reference and owner suite on the committed files reported `6 passed, 138 deselected, 252 warnings in 15.42s`. The warmed-up and executed sources were hash-checked. [Pytest output](results/v2-pytest.log) · [Validation driver](verify_v2.py) · [Source integrity](results/v2-sources.log)

## Normal serving comparison

At concurrency four, three full TraceLab-shaped replays gave 129.961, 117.449 and 137.464 output tokens/s on v2. The median increased 4.13% against the later stock median of 124.812 tokens/s (4.04% against the earlier 124.919). At concurrency one the medians were 90.988 on v2 and 89.481 on the later stock control (+1.68%). Each round generated 4,606 output tokens with 505,920 cached input tokens. The five-phase median TTFTs on v2 were 1,194 ms for 34k, 3,713 ms for 104k, and 1,364 ms for a 34k request arriving during three decode streams. Cold TTFT remained bimodal in both arms.

The repair/tool-use smoke tests show a quality concern. Stock and v2 both missed required boundary examples on both tasks. In the pagination task, stock also produced valid JSON and the right file, old line and repair. V2 lost all four of those criteria in this run. The timetable task's criteria matched. The aggregate score of 0/2 obscures this difference. [Shared campaign results](../results/)

## Commit identities

| Item | Value |
| --- | --- |
| Single independent commit with official nightly parent | `1cdc86742df9cc6631341b43f37113b2b79384fa` |
| Official parent | `a7969e711d0c399ab6e652d833873969d54ad5e4` |
| Fast-forward of the first patch, with identical final tree | `59c14b7f84880b7dec60e59b5e81c8df2ab04677` |
| First patch parent of the fast-forward | `f869c66b8129f95fa9457b20b6ffb6934f304a50` |
| Runtime diff SHA-256 | `8caa288f2db3695bf66eb342e914e45dea1870e8ebb1e20e481f5398ce199aab` |
| Final runtime module SHA-256 | `466e3380d60a92d03df3d5fa43a3378aed87532f1470ec3582252efbc75eeb39` |

Both branch histories can be restored with the official nightly commit as their prerequisite. [Git bundle](branch-v2.bundle) · [Incremental diff from the first patch](increment-v1-to-v2.patch)
