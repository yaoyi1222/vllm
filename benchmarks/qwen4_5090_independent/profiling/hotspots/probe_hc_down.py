"""Test long HC down+inject alternatives identified in the stock GPU trace."""

import argparse
import json
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu


@triton.jit
def fused(x, w, low, inj, m, K: tl.constexpr, R: tl.constexpr, H: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    nm = tl.cdiv(m, BM)
    nn = tl.cdiv(R + H, BN)
    width = 8 * nn
    base = (pid // width) * 8
    group = tl.minimum(nm - base, 8)
    mi = base + (pid % width) % group
    ni = (pid % width) // group
    row = mi * BM + tl.arange(0, BM)
    col = ni * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // BK):
        offset = block * BK + k
        a = tl.load(x + row[:, None] * K + offset[None, :], row[:, None] < m, 0)
        b = tl.load(w + col[:, None] * K + offset[None, :], col[:, None] < R + H, 0)
        acc = tl.dot(a, tl.trans(b), acc)
    value = acc.to(tl.bfloat16)
    scaled = value.to(tl.float32) / H
    tl.store(low + row[:, None] * R + col[None, :], scaled * tl.sigmoid(scaled),
             (row[:, None] < m) & (col[None, :] < R))
    tl.store(inj + row[:, None] * H + col[None, :] - R, value,
             (row[:, None] < m) & (col[None, :] >= R) & (col[None, :] < R + H))


def load_weights(model):
    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    parts = []
    for suffix in ("input_mix_weight_down", "block_inject_weight"):
        key = f"model.language_model.layers.0.attn_hyper_connection.{suffix}.weight"
        with safe_open(model / mapping[key], framework="pt", device="cpu") as src:
            parts.append(src.get_tensor(key).to("cuda", torch.bfloat16))
    assert [list(p.shape) for p in parts] == [[256, 8192], [4, 8192]]
    return torch.cat([*parts, parts[0].new_zeros(12, 8192)])


def methods(x, w):
    rank, hc = 256, 4
    wt = w.T.contiguous()

    def post(z):
        return hc_silu(z[:, :rank], hc), z[:, rank:rank + hc]

    candidates = {
        "stock-padded": lambda: post(F.linear(x, w)),
        "unpad": lambda: post(F.linear(x, w[:rank + hc])),
        "pretranspose-weight": lambda: post(x @ wt),
        "transpose-product": lambda: post((w @ x.T).T.contiguous()),
        "split-aligned-256-and-4": lambda: (hc_silu(F.linear(x, w[:rank]), hc),
                                            F.linear(x, w[rank:rank + hc])),
    }
    for columns in (288, 320):
        padded = torch.cat((w, w.new_zeros(columns - len(w), w.shape[1])))
        candidates[f"pad-{columns}"] = lambda padded=padded: post(F.linear(x, padded))
    def make(bm, bn, warps, stages):
        def call():
            m, k = x.shape
            low, inj = x.new_empty(m, rank), x.new_empty(m, hc)
            fused[(triton.cdiv(m, bm) * triton.cdiv(rank + hc, bn),)](
                x, w, low, inj, m, k, rank, hc, bm, bn, 64, num_warps=warps, num_stages=stages)
            return low, inj
        return call
    for bm, bn, warps, stages in ((32, 32, 4, 3), (64, 32, 4, 3), (64, 64, 4, 3),
                                  (64, 64, 8, 4), (128, 32, 4, 4)):
        candidates[f"fused-{bm}x{bn}-w{warps}s{stages}"] = make(bm, bn, warps, stages)
    return candidates


def run(rows, w, names, flush, trials):
    torch.manual_seed(42 + rows)
    x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
    all_methods = methods(x, w)
    names = names or list(all_methods)
    graphs, keep, numerical = {}, {}, {}
    sample = torch.linspace(0, rows - 1, steps=64, device="cuda").long()
    zref = (x[sample].double() @ w[:260].double().T).bfloat16()
    ref = (F.silu(zref[:, :256].float() / 4).bfloat16(), zref[:, 256:])
    stock = all_methods["stock-padded"]()
    for name in names:
        fn = all_methods[name]
        for _ in range(2):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = fn()
        graphs[name], keep[name] = graph, outputs
        graph.replay()
        report = []
        for actual, goal, baseline in zip(outputs, ref, stock, strict=True):
            approx = actual[sample].float()
            delta = approx - goal.float()
            report.append({
                "relative_l2_vs_fp64_then_bf16": (delta.norm() / goal.float().norm()).item(),
                "max_abs_vs_reference": delta.abs().max().item(),
                "max_abs_vs_stock_all_elements": (actual.float() - baseline.float()).abs().max().item(),
            })
        numerical[name] = report
    rng = random.Random(123)
    observations = {n: {"hot": [], "cold": []} for n in names}
    for regime, replays in (("hot", 12), ("cold", 1)):
        for _ in range(trials):
            sequence = list(names)
            rng.shuffle(sequence)
            for name in sequence:
                if regime == "cold":
                    flush.zero_()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(replays):
                    graphs[name].replay()
                end.record()
                end.synchronize()
                observations[name][regime].append(start.elapsed_time(end) * 1000 / replays)
    return {"rows": rows, "latency_us": observations, "numerical": numerical,
            "median_us": {n: {k: statistics.median(v) for k, v in d.items()}
                          for n, d in observations.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    w = load_weights(args.model)
    flush = torch.empty(160 << 20, device="cuda", dtype=torch.uint8)
    with torch.inference_mode():
        result = {"weight_layer": 0, "w": list(w.shape), "gpu": torch.cuda.get_device_name(),
                  "selection_rows": 3264, "observations": []}
        primary = run(3264, w, None, flush, 13)
        med = primary["median_us"]
        winner = min((n for n in med if n != "stock-padded"),
                     key=lambda n: max(med[n][k] / med["stock-padded"][k] for k in ("hot", "cold")))
        result["candidate"] = winner
        result["observations"].append(primary)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        for rows in (1088, 3573, 4093):
            result["observations"].append(run(rows, w, ["stock-padded", winner], flush, 21))
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["candidate"], [(x["rows"], x["median_us"]["stock-padded"],
                                  x["median_us"][winner]) for x in result["observations"]], flush=True)


if __name__ == "__main__":
    main()
