"""Verify the gated tile dispatch, representative graph timings and its warmup."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

from bench_attention import CASES, benchmark, fixtures, get_module, kernel_metadata


def check_fallback(mods, *, heads, topk):
    inputs = list(fixtures("threshold", 1088))
    n = len(inputs[0])
    inputs[0], inputs[-1] = torch.randn(
        2, n, heads, 256, dtype=torch.bfloat16, device="cuda"
    )
    inputs[3] = inputs[3][:, :topk]
    outputs = []
    for name in ("stock", "v2"):
        out = torch.empty_like(inputs[0])
        mods[name].qsa_nvfp4_triton(*inputs[:-1], out, inputs[-1])
        outputs.append(out)
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    return {"heads": heads, "rows": n, "topk": topk, "exact": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    names = ("stock", "v2")
    mods = {name: get_module(args.folder / f"qsa_{name}.py") for name in names}
    assert torch.cuda.get_device_capability() == (12, 0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    first_wide = (3 * sms) // (2 * 2) + 1
    CASES.update(
        {
            "under": (first_wide - 1, 1, 36864),
            "threshold": (first_wide, 1, 36864),
            "over": (first_wide + 1, 1, 36864),
            "served4096": (4096, 1, 8704),
            "three1728": (1728, 3, 93024),
        }
    )
    v2 = mods["v2"]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "sms": sms,
        "first_wide": first_wide,
        "sha256": {
            n: hashlib.sha256((args.folder / f"qsa_{n}.py").read_bytes()).hexdigest()
            for n in names
        },
        "cases": [],
    }
    for name in (
        "under",
        "threshold",
        "over",
        "served4096",
        "three1728",
        "cold",
        "early",
        "mid",
        "late",
        "mixed",
        "decode1",
        "decode4",
        "decode8",
    ):
        rows = CASES[name][0]
        config = v2._launch_config(rows, 2, 2051, 8)
        assert config[0] == (64 if rows >= first_wide else 32), (name, config)
        row = benchmark(
            name,
            mods,
            samples=20,
            decode_unroll=12,
            prefill_unroll=1,
            page_size=1088,
            cold_l2=True,
        )
        assert not row["failures"], row["failures"]
        assert row["quality"]["v2"]["finite"]
        if config[0] == 32:
            assert row["quality"]["v2"]["equal"]
        times = row["samples_us"]
        row["v2_config"] = config
        row["paired"] = statistics.median(
            a / b for a, b in zip(times["stock"], times["v2"], strict=True)
        )
        report["cases"].append(row)
        print(name, config, row["paired"], row["quality"]["v2"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["fallback"] = [
        check_fallback(mods, heads=32, topk=512),
        check_fallback(mods, heads=16, topk=4),
    ]
    assert v2._launch_config(first_wide, 2, 2051, 16)[0] == 32
    assert v2._launch_config(first_wide, 2, 19, 8)[0] == 32
    # Verify the production warmup dispatch can compile every serving split.
    backing = torch.empty(2, 2, 1088, 288, device="cuda", dtype=torch.uint8)
    table = torch.zeros(3, 136, device="cuda", dtype=torch.int32)
    splits = v2.warmup_qsa_nvfp4_triton(
        backing, table, num_query_heads=16, block_topk=512, compress_ratio=4
    )
    expected = {v2._launch_config(n, 2, 2051, 8)[1] for n in range(1, 8193)}
    assert set(splits) == expected
    report["warmup"] = sorted(splits)
    ptx = args.output.parent / "v2-ptx"
    ptx.mkdir(exist_ok=True)
    report["kernel_metadata"] = {
        n: kernel_metadata(mod, ptx) for n, mod in mods.items()
    }
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
