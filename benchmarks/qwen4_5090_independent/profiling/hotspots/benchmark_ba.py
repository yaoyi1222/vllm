"""Compare the stock Marlin and pre-expanded BF16 paths on checkpoint GDN gates."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import vllm
from safetensors import safe_open
from vllm.model_executor.kernels.linear.mxfp8.emulation import (
    EmulationMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.workspace import init_workspace_manager


def linear(impl, weight, scale):
    n, k = weight.shape
    kernel = impl(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    layer = torch.nn.Module()
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    layer.params_dtype = torch.bfloat16
    layer.bias = None
    layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    kernel.process_weights_after_loading(layer)
    return layer, kernel


def weights(model, ids):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def get(key):
        with safe_open(model / index[key], framework="pt") as f:
            return f.get_tensor(key).cuda()

    result = []
    for idx in ids:
        prefix = f"model.language_model.layers.{idx}.linear_attn.in_proj_"
        w = torch.cat([get(prefix + s + ".weight") for s in ("b", "a")])
        scales = torch.cat([get(prefix + s + ".weight_scale") for s in ("b", "a")])
        qkvz = torch.cat([get(prefix + s + ".weight") for s in ("qkv", "z")])
        qs = torch.cat([get(prefix + s + ".weight_scale") for s in ("qkv", "z")])
        assert w.shape == (64, 2048) and qkvz.shape == (12288, 2048)
        reference = dequant_mxfp8_to_bf16(w, scales)
        stock = linear(MarlinMxfp8LinearKernel, w, scales)
        candidate = linear(EmulationMxfp8LinearKernel, w, scales)
        assert candidate[0].weight.dtype == torch.bfloat16
        assert torch.equal(reference, candidate[0].weight)
        result.append(
            (
                stock,
                candidate,
                linear(FlashInferCutlassMxfp8LinearKernel, qkvz, qs),
                reference,
            )
        )
    return result


def mm(linear_op, x):
    layer, kernel = linear_op
    return kernel.apply_weights(layer, x)


def captured(fn, stream):
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def samples(fn_a, fn_b, stream, count, layers, replays):
    graphs = [captured(fn, stream) for fn in (fn_a, fn_b)]
    timed = [[], []]
    for graph, _ in graphs:
        for _ in range(8):
            graph.replay()
    torch.accelerator.synchronize()
    for i in range(count):
        for arm in (0, 1) if i % 2 == 0 else (1, 0):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[arm][0].replay()
            stop.record()
            stop.synchronize()
            timed[arm].append(start.elapsed_time(stop) * 1000 / (replays * layers))
    med = [statistics.median(arm) for arm in timed]
    return {
        "stock_us": timed[0],
        "candidate_us": timed[1],
        "median_us": med,
        "speedup": med[0] / med[1],
    }


def test_shape(rows, layers, stream, rounds):
    gen = torch.Generator(device="cuda").manual_seed(614 + rows)
    inputs = [
        torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda", generator=gen)
        for _ in layers
    ]
    validation = []
    for (stock, candidate, _, reference), x in zip(layers, inputs):
        a, b = mm(stock, x), mm(candidate, x)
        ref = x.double() @ reference.double().T
        a64, b64 = a.double(), b.double()
        nonfinite = int(
            (~torch.isfinite(a64) | ~torch.isfinite(b64) | ~torch.isfinite(ref)).sum()
        )
        if nonfinite:
            raise ValueError(f"Nonfinite BA outputs: {nonfinite}")
        ref_norm = ref.norm()
        validation.append(
            {
                "elements": a.numel(),
                "different": int((a != b).sum()),
                "max_abs": (a64 - b64).abs().max().item(),
                "stock_rel_l2_vs_fp64": ((a64 - ref).norm() / ref_norm).item(),
                "candidate_rel_l2_vs_fp64": ((b64 - ref).norm() / ref_norm).item(),
                "pair_rel_l2": ((a64 - b64).norm() / ref_norm).item(),
                "stock_diff_correctly_rounded": int((a != ref.bfloat16()).sum()),
                "candidate_diff_correctly_rounded": int((b != ref.bfloat16()).sum()),
            }
        )

    def call(arm, pair):
        last = None
        for layer, x in zip(layers, inputs):
            qkv = mm(layer[2], x) if pair else None
            last = (qkv, mm(layer[arm], x))
        return last

    results = {}
    for pair in (False, True):
        results["qkvz_plus_ba" if pair else "ba"] = samples(
            lambda pair=pair: call(0, pair),
            lambda pair=pair: call(1, pair),
            stream,
            rounds,
            len(layers),
            2 if rows > 256 else 8,
        )
    return {"rows": rows, "accuracy": validation, **results}


@torch.inference_mode()
def main(args):
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    init_workspace_manager(torch.device("cuda", 0))
    ids = [0, 1, 4, 8, 12, 16, 28, 36]
    result = {
        "gpu": torch.cuda.get_device_name(),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "layer_ids": ids,
        "results": [],
        "rounds": args.rounds,
        "checkpoint_index_sha256": hashlib.sha256(
            (args.model / "model.safetensors.index.json").read_bytes()
        ).hexdigest(),
        "protocol": "Alternating warm CUDA graphs. Each graph visits 8 distinct checkpoint layers. Timings are per layer. BA-only can fit in L2. Serial QKVZ then BA rotates >192 MiB of weights and includes activation quantization. Inputs are seeded BF16.",
    }
    with set_default_torch_dtype(torch.bfloat16):
        layers = weights(args.model, ids)
        stream = torch.cuda.Stream()
        for rows in args.rows:
            report = test_shape(rows, layers, stream, args.rounds)
            result["results"].append(report)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
            print(
                rows,
                report["ba"]["median_us"],
                report["qkvz_plus_ba"]["median_us"],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 2, 4, 8, 64, 256, 3264, 4093]
    )
    parser.add_argument("--rounds", type=int, default=13)
    main(parser.parse_args())
