### Motivation

Qwen4-35B-A3B has 16 query heads, two KV heads and 256 features per head. The default RTX 5090 QSA kernel dequantizes NVFP4 cache values to FP16 and uses an SM120 `m16n8k16` Tensor Core instruction. Placing eight query heads on the 16-row side of the probability × value product leaves half the rows unused.

### Modifications

For eight query heads per KV head and the existing SM120 32-token tile, compute `(Vᵀ × Pᵀ)ᵀ` for both even and odd features. An additional row in the existing reference test selects one value with a zero gate, so every output lane equals half its corresponding dequantized value exactly.

This branch starts at official vLLM `a7969e711d0c399ab6e652d833873969d54ad5e4`. The opt-in CUDA kernel proposed in #73422 shares KV loads between paired query rows. The change here adjusts the value product within each individual query row in the default Triton implementation.

### Result

On one RTX 5090 (450 W power cap), Python 3.14.11, PyTorch 2.14.0+cu132 and Triton 3.8.0, the number of static `mma.sync.aligned.m16n8k16` instructions in the split-K main loop drops from 32 to 24. All ten tested operator shapes produced bitwise identical BF16 outputs.

The table summarizes 24 pairs per shape after 192 MiB of L2 eviction before each timed CUDA graph. Every graph contains one call to the runtime wrapper, including the split merge when used. Baseline/candidate order alternates. Speedup is the median of paired ratios. Time columns are separate medians.

| Query rows | Prior context | Stock (µs) | PR (µs) | Paired speedup (interquartile range) |
| --- | ---: | ---: | ---: | ---: |
| Prefill, 1,088 | 4,352 | 611.33 | 579.94 | 1.053× (1.053–1.055) |
| Prefill, 1,088 | 34,816 | 614.77 | 585.17 | 1.051× (1.049–1.054) |
| Prefill, 1,088 | 136,000 | 634.75 | 602.11 | 1.055× (1.053–1.056) |
| Prefill, 4,352 | 34,816 | 2,419.71 | 2,272.26 | 1.064× (1.064–1.066) |
| Decode, 1 | 65,536 | 10.24 | 10.21 | 1.003× (0.997–1.004) |
| Decode, 4 | about 32,768 | 16.37 | 15.41 | 1.003× (0.998–1.141) |
| Decode, 8 | about 16,384 | 22.53 | 18.43 | 1.116× (1.108–1.222) |

Run the CUDA reference and model owner checks after applying this commit to a matching vLLM checkout.

```bash
python3 -m pytest -q tests/models/qwen4_exp/test_qsa_reference.py -k nvfp4_triton
```

Tested commit `f869c66b8129f95fa9457b20b6ffb6934f304a50`, with the committed module loaded in the test process and the matching test source. Pytest reported `5 passed, 138 deselected, 257 warnings in 23.52s`.

The single-patch completions API run replayed six three-turn TraceLab sessions with reconstructed content and concurrency four. Stock produced 121.759, 124.919 and 131.413 output tokens/s. This patch produced 120.017, 137.160 and 121.710. The two arms used identical cache hits and output budgets. Both produced identical criterion scores on the two repair/tool-use tests, including a missed boundary-example criterion in each. The current whole-workload comparison does not establish a throughput gain.

### Details

The synthetic operator benchmark uses up to 512 unique selectable four-token blocks per query, a shuffled physical page table and the serving cache format with 1,088 KV tokens per page. Single-row decode times are similar in both arms. Public API throughput and time to first token depend on the model's other operators, the query mix and cache reuse.

Patch applicability was checked at upstream main `01aeb8a5058b731264dd396041fca1e42bf48a5c`. Applicable pre-commit hooks passed except whole-repository `ty` on macOS, which reported the same 27 diagnostics in the clean baseline at identical locations. Both changed files passed a Linux-targeted type check.

<details>
<summary>Pull Request Checklist</summary>

- [x] I used vLLM's `/pr-checklist` skill.
- [x] AI assistance was used during the creation of this PR.
- [x] **Design Fit**. The code change is local to the affected QSA specialization.
- [x] **Testing and Validation**. GPU reference and owner tests pass on the RTX 5090.
- [x] **Code Quality and Style**. The existing CI selection includes the extended test.
- [x] **Pull Request Contents**. Timing and correctness evidence specify the hardware, input shapes and compared implementation.

</details>
