"""Compare Qwen4's default NVFP4 attention and isolated edits on identical GPU tensors."""

import argparse
import gc
import hashlib
import importlib.util
import json
import re
import statistics
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import triton

from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4_triton as official


# (query rows, number of ongoing requests, context before the first row)
CASES = {
    "decode1": (1, 1, 65536),
    "decode4": (4, 4, 32768),
    "decode8": (8, 8, 16384),
    "short": (1, 1, 255),
    "cold": (1088, 1, 0),
    "early": (1088, 1, 4352),
    "mid": (1088, 1, 34816),
    "late": (1088, 1, 136000),
    "wide": (4352, 1, 34816),
    "mixed": (513, 2, 65280),
}


def fixtures(name, page_size):
    rows, num_requests, start = CASES[name]
    torch.manual_seed(731)
    generator = np.random.default_rng(731)
    if name == "mixed":
        lengths = [1, rows - 1]
    else:
        lengths = [rows // num_requests] * num_requests
    starts = [start - i * 13 for i in range(num_requests)]
    positions = np.concatenate([np.arange(s, s + n) for s, n in zip(starts, lengths)])
    req_ids = np.repeat(np.arange(num_requests), lengths)
    pages_per_request = (int(positions.max()) + page_size) // page_size
    num_pages = num_requests * pages_per_request
    # The actual KV pool is block/head/token, with K and V packed in one 288B row.
    backing = torch.empty(
        num_pages, 2, page_size, 288, device="cuda", dtype=torch.uint8
    )
    k, v = backing.transpose(1, 2).split(144, dim=-1)
    for cache in (k, v):
        cache[..., :128].random_(256)
        # Normal, positive E4M3, exponents -4 .. -1.
        cache[..., 128:].random_(24, 54)
    blocks = np.full((rows, 512), -1, dtype=np.int32)
    for i, pos in enumerate(positions):
        visible = int(pos + 1) // 4
        count = min(visible, 512)
        blocks[i, :count] = generator.choice(visible, count, replace=False)
    max_model_len = 147456
    table = torch.full(
        (num_requests, (max_model_len + page_size - 1) // page_size),
        -1,
        device="cuda",
        dtype=torch.int32,
    )
    table[:, :pages_per_request] = torch.randperm(
        num_pages, device="cuda", dtype=torch.int32
    ).view(num_requests, pages_per_request)
    q, gate = torch.randn(2, rows, 16, 256, device="cuda", dtype=torch.bfloat16)
    return (
        q,
        k,
        v,
        torch.as_tensor(blocks, device="cuda"),
        table,
        torch.as_tensor(req_ids, device="cuda", dtype=torch.int32),
        torch.as_tensor(positions, device="cuda"),
        4,
        gate,
    )


def get_module(path):
    name = path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def kernel_metadata(mod, dest):
    result = []
    try:
        table = mod._qsa_nvfp4_splitk_kernel.device_caches[torch.cuda.current_device()][
            0
        ]
        for key, kernel in table.items():
            ptx = kernel.asm["ptx"]
            slug = hashlib.sha256(str(key).encode()).hexdigest()[:10]
            (dest / f"{mod.__name__}-{slug}.ptx").write_text(ptx)
            result.append(
                {
                    "key": slug,
                    "regs": kernel.n_regs,
                    "spills": kernel.n_spills,
                    "mma": dict(
                        (op, ptx.count(op))
                        for op in sorted(set(re.findall(r"mma\.sync[^ ;\n]+", ptx)))
                    ),
                }
            )
    except (AttributeError, KeyError, TypeError) as exc:
        result.append({"error": str(exc)})
    return result


def benchmark(
    name, mods, *, samples, decode_unroll, prefill_unroll, page_size, cold_l2
):
    inputs = fixtures(name, page_size)
    q, *_, gate = inputs
    args = inputs[:-1]
    n = 1 if cold_l2 else (decode_unroll if len(q) <= 8 else prefill_unroll)
    out = {op: torch.empty_like(q) for op in mods}
    diffs = {}
    failures = {}
    mods = dict(mods)
    for op, mod in list(mods.items()):
        try:
            mod.qsa_nvfp4_triton(*args, out[op], gate)
            got = out[op].float()
            reference = out["stock"].float()
            delta = (got - reference).abs()
            diffs[op] = dict(
                max_abs=delta.max().item(),
                rms=delta.square().mean().sqrt().item(),
                finite=bool(got.isfinite().all()),
                equal=bool(torch.equal(got, reference)),
            )
            torch.testing.assert_close(got, reference, atol=0.02, rtol=0.02)
        except Exception:
            if op == "stock":
                raise
            failures[op] = traceback.format_exc()
            print(name, op, failures[op], flush=True)
            del mods[op]
    graphs = {}
    for op, mod in mods.items():
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                mod.qsa_nvfp4_triton(*args, out[op], gate)
        graphs[op] = g
    for _ in range(6):
        for g in graphs.values():
            g.replay()
    torch.cuda.synchronize()
    times = {op: [] for op in mods}
    marks = {}
    eviction = (
        torch.ones(192 * 1024 * 1024, device="cuda", dtype=torch.uint8)
        if cold_l2
        else None
    )
    for j in range(samples):
        order = list(graphs)
        if j % 2:
            order.reverse()
        for op in order:
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            if eviction is not None:
                eviction.add_(1)
            begin.record()
            graphs[op].replay()
            end.record()
            marks.setdefault(op, []).append((begin, end))
    torch.cuda.synchronize()
    for op, marks_op in marks.items():
        times[op] = [begin.elapsed_time(end) * 1000 / n for begin, end in marks_op]
    med = {op: statistics.median(x) for op, x in times.items()}
    return {
        "case": name,
        "shape": CASES[name],
        "page_size": page_size,
        "geometry": official._launch_config(len(q), 2, 2051),
        "unroll": n,
        "cold_l2": cold_l2,
        "quality": diffs,
        "failures": failures,
        "samples_us": times,
        "median_us": med,
        "speedup": {op: med["stock"] / value for op, value in med.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", type=Path)
    parser.add_argument("--names", default="stock,qk,pv,both,group")
    parser.add_argument("--cases", default="decode1,decode4,early,late")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", default=10, type=int)
    parser.add_argument("--page-size", default=1088, type=int)
    parser.add_argument("--decode-unroll", default=12, type=int)
    parser.add_argument("--prefill-unroll", default=2, type=int)
    parser.add_argument("--cold-l2", action="store_true")
    args = parser.parse_args()
    names = args.names.split(",")
    assert names[0] == "stock"
    mods = {op: get_module(args.variants / f"qsa_{op}.py") for op in names}
    original = Path(official.__file__).read_bytes()
    assert original == (args.variants / "qsa_stock.py").read_bytes()
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        source_sha256=hashlib.sha256(original).hexdigest(),
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ptx_dir = args.output.parent / "ptx"
    ptx_dir.mkdir(exist_ok=True)
    for name in args.cases.split(","):
        entry = benchmark(
            name,
            mods,
            samples=args.samples,
            decode_unroll=args.decode_unroll,
            prefill_unroll=args.prefill_unroll,
            page_size=args.page_size,
            cold_l2=args.cold_l2,
        )
        report["cases"].append(entry)
        print(
            name,
            json.dumps(entry["median_us"]),
            json.dumps(entry["speedup"]),
            flush=True,
        )
        report["kernel_metadata"] = {
            op: kernel_metadata(mod, ptx_dir) for op, mod in mods.items()
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
