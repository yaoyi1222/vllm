"""Time the two GDN convolution paths on one RTX 5090. Requires the pinned vLLM."""

import argparse
import itertools
import json
import statistics
from pathlib import Path

import torch
import vllm

from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import gdn_prefill_conv
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (
    fused_post_conv_prep,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata


def capture(fn):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn()
    return graph, outputs


def replay_us(graph, launches):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(launches):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / launches


def run(decodes, prefills, rounds, launches):
    h, hv, d = 16, 32, 128
    dim = (2 * h + hv) * d
    lengths = [1] * decodes + list(prefills)
    total = sum(lengths)
    count = len(lengths)
    gen = torch.Generator(device="cuda").manual_seed(4347 + total)

    def normal(*size, dtype=torch.bfloat16):
        return torch.randn(*size, device="cuda", generator=gen, dtype=dtype)

    # QKV and a/b are noncontiguous row slices of the real fused projections.
    x = normal(total, dim + hv * d)[:, :dim]
    b, a = normal(total, 2 * hv).split(hv, dim=1)
    weight = normal(dim, 4) * 0.5
    A_log = normal(hv, dtype=torch.float32)
    dt_bias = normal(hv)
    state = normal(2 * count + 1, 3, dim).transpose(1, 2)
    slots = torch.arange(1, 2 * count + 1, 2, dtype=torch.int32, device="cuda")
    has_state = torch.tensor(
        [i > 0 or decodes == 1 for i in range(decodes)]
        + [i % 2 == 1 for i in range(len(prefills))],
        device="cuda",
    )
    qsl_cpu = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)
    qsl = qsl_cpu.cuda()
    nums, batch_ptr, offset_ptr = compute_causal_conv1d_metadata(
        qsl_cpu, device=torch.device("cuda")
    )
    m = GDNAttentionMetadata(
        num_prefills=len(prefills),
        num_prefill_tokens=sum(prefills),
        num_decodes=decodes,
        num_decode_tokens=decodes,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=total,
        nums_dict=nums,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=offset_ptr,
        prefill_query_start_loc=qsl[decodes:] - decodes,
        prefill_state_indices=slots[decodes:],
        prefill_has_initial_state=has_state[decodes:],
    )

    state_a, state_b = state.clone(), state.clone()

    def old():
        raw = causal_conv1d_fn(
            x.T,
            weight,
            None,
            activation="silu",
            conv_states=state_a,
            has_initial_state=has_state,
            cache_indices=slots,
            query_start_loc=qsl,
            metadata=m,
        ).T
        prepared = fused_post_conv_prep(
            raw[decodes:],
            a[decodes:],
            b[decodes:],
            A_log,
            dt_bias,
            h,
            d,
            d,
            output_g_exp=True,
        )
        return (raw[:decodes], *prepared)

    def new():
        raw = causal_conv1d_fn(
            x[:decodes].T,
            weight,
            None,
            conv_states=state_b,
            activation="silu",
            has_initial_state=has_state[:decodes],
            cache_indices=slots[:decodes],
            query_start_loc=qsl[: decodes + 1],
            metadata=m,
            num_prefix_chunks=decodes,
        ).T
        prepared = gdn_prefill_conv(
            x[decodes:],
            weight,
            state_b,
            m.prefill_query_start_loc,
            m.prefill_state_indices,
            m.prefill_has_initial_state,
            a[decodes:],
            b[decodes:],
            A_log,
            dt_bias,
            h,
            d,
            output_g_exp=True,
        )
        return (raw, *prepared)

    ref, act = old(), new()
    names = ["decode", "q", "k", "v", "g", "beta"]
    errors = {}
    for name, observed, target in zip(names, act, ref, strict=True):
        errors[name] = (observed.float() - target.float()).abs().max().item()
        if name == "decode":
            assert torch.equal(observed, target)
        # Tolerances from upstream test_gdn_prefill_conv_kernel_matches_stock.
        tol = (0.032, 2**-7) if name in ("v", "decode") else (0.0125, 2**-7)
        if name in ("g", "beta"):
            tol = (1e-5, 1e-4)
        torch.testing.assert_close(observed, target, atol=tol[0], rtol=tol[1])
    torch.testing.assert_close(state_a, state_b, atol=0, rtol=0)
    del ref, act
    graphs = [capture(old), capture(new)]
    samples = [[], []]
    for g, _ in graphs:
        for _ in range(16):
            g.replay()
    torch.cuda.synchronize()
    for r in range(rounds):
        for i in [0, 1] if r % 2 == 0 else [1, 0]:
            samples[i].append(replay_us(graphs[i][0], launches))
    medians = list(map(statistics.median, samples))
    return {
        "decode_requests": decodes,
        "prefill_query_tokens": prefills,
        "cuda_graph_us": {"stock": samples[0], "split": samples[1]},
        "median_stock_us": medians[0],
        "median_split_us": medians[1],
        "speedup": medians[0] / medians[1],
        "max_abs_diff": errors,
        "conv_cache_bit_exact": True,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=17)
    parser.add_argument("--launches", type=int, default=32)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "1:8",
            "3:64",
            "1:256",
            "3:1024",
            "3:4096",
            "1:8192",
            "2:1536,257",
            "2:4096,17",
        ],
    )
    args = parser.parse_args()
    report = {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "torch_cuda": torch.version.cuda,
        "rounds": args.rounds,
        "launches_per_round": args.launches,
        "protocol": "alternating stock/candidate order; prebuilt scheduler metadata; "
        "CUDA graph replay; real CUDA kernels; excludes recurrence and remaining layers",
        "results": [],
    }
    for case in args.cases:
        n, p = case.split(":")
        row = run(int(n), [int(x) for x in p.split(",")], args.rounds, args.launches)
        report["results"].append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(
            case,
            row["median_stock_us"],
            row["median_split_us"],
            row["speedup"],
            flush=True,
        )


if __name__ == "__main__":
    main()
