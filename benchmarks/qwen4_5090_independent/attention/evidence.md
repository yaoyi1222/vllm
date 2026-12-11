# RTX 5090 NVFP4 QSA value product

The default SM120 Triton attention kernel processes 16 query heads in groups of eight over two KV heads. Its original probability × value multiplication puts eight query heads on the 16-row side of an `m16n8k16` tensor-core instruction. Transposing this product puts all eight heads on the eight-column side. In the emitted 32-token loop, the number of static `mma.sync.aligned.m16n8k16` instructions drops from 32 to 24. The normal QK operation stays in its existing orientation.

The runtime change is one block in `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`. The eight-head specialization uses the existing SM120 launch tile. The backend already requires a head dimension of 256 for NVFP4. The test extends the existing NVFP4 reference test with a row whose gated output must exactly equal half of the one selected value.

## Provenance

| Item | Value |
| --- | --- |
| Official vLLM nightly | `a7969e711d0c399ab6e652d833873969d54ad5e4` |
| Independent commit on the nightly | `f869c66b8129f95fa9457b20b6ffb6934f304a50` |
| Patch applicability checked against main | `01aeb8a5058b731264dd396041fca1e42bf48a5c` |
| Installed stock module SHA-256 | `6c05aaafb23107c62b4ba10bc5599d6737d19691fd9a4f42474177da6a84ad5e` |
| Final candidate module SHA-256 | `00c9b0f01b0e87e4047631c7d231faf7944d24b768b9524efbdd168ed3cb7dc8` |
| Test system | 1 × GeForce RTX 5090, 32,607 MiB, 450 W cap, driver 595.91.07 |
| Runtime | Python 3.14.11, PyTorch 2.14.0+cu132, Triton 3.8.0 |

The patch starts from official vLLM. A December 11 search of vllm-project/vllm found a separate opt-in native CUDA implementation using a shared-memory union of the selected blocks of two speculative rows. This change works on each row independently in the default Triton implementation. Searches for `QSA "value MMA"` and `QSA "transpose" NVFP4` returned no NVIDIA implementation of this value-product change. [Upstream PR 73422](https://github.com/vllm-project/vllm/pull/73422)

## First ablation

The fixture uses 16 BF16 query heads, two independently initialized KV heads, 256 features, 512 unique selectable four-token blocks per row and physically shuffled pages of 1,088 tokens. The cache stores random finite block scales and packed E2M1 values. One fixed seed gives each implementation identical keys, values, gates and selected tokens. The page table width covers 147,456 tokens. These are operator inputs shaped for the model. The selected IDs in this experiment come from the fixture.

The table reports median graph replay time over eight alternating forward and reverse orders after a warmup. One decode graph runs 12 operations and a prefill graph runs two. The timing includes the split merge. The caller creates tensors and the graph outside the timed region. All four P×V results matched stock bit for bit. [Raw samples, quality checks and PTX counts](results/screen.json)

| Query rows | Prior context | Stock, µs | P×V transpose, µs | Stock time / candidate time |
| --- | ---: | ---: | ---: | ---: |
| Decode 1 | 65,536 | 5.26 | 5.26 | 1.000× |
| Decode 4 | about 32,768 per request | 8.50 | 7.99 | 1.064× |
| Prefill 1,088 | 4,352 | 593.99 | 557.65 | 1.065× |
| Prefill 1,088 | 136,000 | 608.83 | 573.52 | 1.062× |

Transposing only QK increased the long-prefix prefill time from 609 to 862 µs. Transposing both products gave 620 µs. Computing physical page offsets by compression group gave 692 µs, and joining dequantized feature halves before both products gave 657 µs.

## Independent cold-cache validation of the final commit

This run used the committed implementation, a single operation per CUDA graph, 24 pairs per shape and 192 MiB of GPU reads and writes before each timed graph. The two implementations ran in alternating order. The medians in the time columns are calculated separately. The paired speedup column gives the median of the 24 ratios; the brackets contain their 25th and 75th percentiles. All ten candidate BF16 output tensors matched stock exactly. [Raw samples](results/cold.json) · [Emitted PTX](results/stock-candidate-ptx.tgz)

| Shape | Stock, µs | Candidate, µs | Paired speedup [Q1, Q3] |
| --- | ---: | ---: | ---: |
| 1,088-row prefill, empty starting context | 195.23 | 188.42 | 1.043× [1.033, 1.048] |
| 1,088-row prefill, 4,352 prior tokens | 611.33 | 579.94 | 1.053× [1.053, 1.055] |
| 1,088-row prefill, 34,816 prior tokens | 614.77 | 585.17 | 1.051× [1.049, 1.054] |
| 1,088-row prefill, 136,000 prior tokens | 634.75 | 602.11 | 1.055× [1.053, 1.056] |
| 4,352-row prefill, 34,816 prior tokens | 2,419.71 | 2,272.26 | 1.064× [1.064, 1.066] |
| 513 mixed query rows | 342.00 | 325.63 | 1.050× [1.046, 1.050] |
| 1-row decode, 255 prior tokens | 8.19 | 8.19 | 1.000× [0.998, 1.004] |
| 1-row decode, 65,536 prior tokens | 10.24 | 10.21 | 1.003× [0.997, 1.004] |
| 4-row decode | 16.37 | 15.41 | 1.003× [0.998, 1.141] |
| 8-row decode | 22.53 | 18.43 | 1.116× [1.108, 1.222] |

Short decode timings cluster at discrete values. Dividing the two separate median times yields 1.062× at four rows and 1.222× at eight. The paired ratios show the variation across individual runs. Prefill results are stable across both ways of summarizing the data.

All four kernel/reference cases and the real QSA owner test ran on the same 5090. Pytest reported `5 passed, 138 deselected, 257 warnings in 23.52s`. The test and kernel byte hashes matched the committed files. [Pytest output](results/pytest.log) · [GPU and clock at validation start](results/validation-gpu.csv)

## Reproduction

The combined patch includes the runtime change and reference test. The Git bundle preserves the original independent commit and requires its named nightly parent. The experiment runner can apply the runtime change on its own when measuring the API. [Git bundle](branch.bundle) · [Combined PR diff](pr.patch) · [Runtime diff](attention.patch) · [Test diff](test-attention.patch)

From this directory, use the following commands in the matching official image, with a writable checkout at the named nightly in `QSA_REPO`.

```bash
source_file=vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py
git -C "$QSA_REPO" show "a7969e711d0c399ab6e652d833873969d54ad5e4:$source_file" > stock.py
python3 make_variants.py stock.py variants
git -C "$QSA_REPO" apply --check "$PWD/pr.patch"
git -C "$QSA_REPO" apply "$PWD/pr.patch"
cp "$QSA_REPO/$source_file" variants/qsa_candidate.py
python3 bench_attention.py variants --names stock,qk,pv,both,group,dense \
  --cases decode1,early,late,decode4 --samples 8 --output results/screen.json
python3 bench_attention.py variants --names stock,candidate --cold-l2 \
  --cases decode1,decode4,decode8,short,cold,early,mid,late,wide,mixed \
  --samples 24 --output results/cold.json
python3 run_kernel_tests.py "$QSA_REPO" variants/qsa_candidate.py
```

The complete macOS pre-commit run passed its applicable hooks except the repository-wide `ty` check. It emitted the same 27 diagnostics at identical source locations on clean stock and on the patch. The changed test and implementation both passed `ty check --python-version 3.11 --python-platform linux`. [Candidate check](results/precommit.log) · [Clean stock check](results/stock-precommit-ty.log) · [Scoped Linux target](results/ty-linux-scoped.log)
