"""Measure stock and patched Qwen GDN _forward_core in separate A/B/B/A processes.

Run with the pinned CUDA wheel and its upstream tests tree on PYTHONPATH.
The source directories each contain qwen_gdn_linear_attn.py and causal_conv1d.py.
"""

import argparse
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def install_sources(folder):
    files = {
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": folder
        / "qwen_gdn_linear_attn.py",
        "vllm.model_executor.layers.mamba.ops.causal_conv1d": folder
        / "causal_conv1d.py",
    }

    class Sources:
        def find_spec(self, fullname, path=None, target=None):
            if fullname in files:
                return importlib.util.spec_from_file_location(fullname, files[fullname])

    sys.meta_path.insert(0, Sources())
    return files


def worker(args):
    files = install_sources(args.stock if args.arm == "stock" else args.candidate)
    import torch
    from safetensors import safe_open

    from tests.conftest import dist_init
    from tests.v1.attention.utils import (
        BatchSpec,
        create_common_attn_metadata,
        create_vllm_config,
    )
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.kv_cache_interface import MambaSpec

    folder = args.results
    prefix = "model.language_model.layers.0.linear_attn"
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    weights = {}
    for suffix in ("conv1d.weight", "A_log", "dt_bias"):
        name = f"{prefix}.{suffix}"
        with safe_open(args.model / index["weight_map"][name], framework="pt") as f:
            weights[suffix] = f.get_tensor(name)

    rows = []
    with contextmanager(dist_init.__wrapped__)(), torch.inference_mode():
        device = torch.device("cuda")
        cfg = create_vllm_config(
            model_name=str(args.model),
            dtype="bfloat16",
            max_model_len=147456,
            block_size=1088,
            max_num_seqs=8,
            max_num_batched_tokens=4096,
        )
        cfg.cache_config.enable_prefix_caching = False
        cfg.cache_config.mamba_ssm_cache_dtype = "bfloat16"
        cfg.additional_config = {"gdn_prefill_backend": "flashinfer"}
        config = cfg.model_config.hf_text_config
        h, hv = config.linear_num_key_heads, config.linear_num_value_heads
        k, v = config.linear_key_head_dim, config.linear_value_head_dim
        assert (h, hv, k, v) == (16, 32, 128, 128)
        conv_dim = 2 * h * k + hv * v
        shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
            1,
            h,
            hv,
            k,
            v,
            config.linear_conv_kernel_dim,
            0,
        )
        with (
            set_current_vllm_config(cfg),
            torch.device(device),
            set_default_torch_dtype(torch.bfloat16),
        ):
            layer = QwenGatedDeltaNetAttention(
                config,
                cfg,
                prefix=prefix,
                gqa_interleaved_layout=False,
                overlap_ba_proj=True,
            )
        layer.load_state_dict(weights, strict=False)
        builder = GDNAttentionMetadataBuilder(
            MambaSpec(block_size=1088, shapes=shapes, dtypes=(torch.bfloat16,) * 2),
            [prefix],
            cfg,
            device,
        )
        assert builder.gdn_prefill_backend == layer.gdn_prefill_backend == "flashinfer"

        for prefill in (3264, 4093):
            gen = torch.Generator(device="cuda").manual_seed(731 + prefill)

            def normal(*size, generator=gen):
                return (
                    torch.randn(
                        *size, generator=generator, dtype=torch.bfloat16, device=device
                    )
                    * 0.1
                )

            n = 3
            total = prefill + n
            batch = BatchSpec(
                seq_lens=[32769] * n + [32768 + prefill], query_lens=[1] * n + [prefill]
            )
            common = create_common_attn_metadata(batch, 1088, device)
            # This benchmark resumes a live conv/SSM slot per request. Extra slots
            # carry nonzero sentinel states and are checked in the output snapshot.
            slots = torch.tensor([5, 1, 7, 3], device=device, dtype=torch.int32)
            common = common.replace(
                block_table_tensor=slots[:, None]
                .expand_as(common.block_table_tensor)
                .contiguous(),
                is_prefilling=torch.tensor([False] * n + [True]),
            )
            with set_current_vllm_config(cfg):
                meta = builder.build(0, common)
            assert (meta.num_decodes, meta.num_prefill_tokens) == (n, prefill)
            projected = normal(total, conv_dim + hv * v)
            x = projected[:, :conv_dim]
            b, a = normal(total, 2 * hv).split(hv, dim=-1)
            initial = tuple(normal(9, *s) for s in shapes)
            layer.kv_cache = tuple(t.clone() for t in initial)
            out = torch.empty(total, hv, v, dtype=torch.bfloat16, device=device)
            start, stop = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            elapsed = []
            input_hash = hashlib.sha256()
            for tensor in (projected, b, a, *initial):
                input_hash.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
            with set_current_vllm_config(cfg), set_forward_context({prefix: meta}, cfg):
                for step in range(16 + args.samples):
                    for current, original in zip(layer.kv_cache, initial):
                        current.copy_(original)
                    out.fill_(float("nan"))
                    torch.accelerator.synchronize()
                    start.record()
                    layer._forward_core(x, b, a, out)
                    stop.record()
                    stop.synchronize()
                    if step >= 16:
                        elapsed.append(start.elapsed_time(stop) * 1000)
            assert torch.isfinite(out).all()
            if args.batch_index in (0, 1):
                torch.save(
                    [out.cpu(), *(t.cpu() for t in layer.kv_cache)],
                    folder / f"{args.arm}-{prefill}.pt",
                )
            rows.append(
                {
                    "prefill": prefill,
                    "us": elapsed,
                    "qkv_stride": x.stride(),
                    "ba_stride": a.stride(),
                    "initial_inputs_sha256": input_hash.hexdigest(),
                }
            )
        assert all(
            Path(sys.modules[name].__file__).resolve() == p.resolve()
            for name, p in files.items()
        )
        info = {
            "arm": args.arm,
            "gpu": torch.cuda.get_device_name(),
            "rows": rows,
            "source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files.values()
            },
        }
        (folder / f"{args.batch_index}.json").write_text(json.dumps(info))


def run(args):
    import torch

    with tempfile.TemporaryDirectory(prefix="gdn-core-", dir=args.out.parent) as temp:
        folder = Path(temp)
        samples = []
        for i, arm in enumerate(("stock", "candidate", "candidate", "stock")):
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    *sys.argv[1:],
                    "--arm",
                    arm,
                    "--batch-index",
                    str(i),
                    "--results",
                    str(folder),
                ],
                check=True,
            )
            samples.append(json.loads((folder / f"{i}.json").read_text()))
        cases = []
        for prefill in (3264, 4093):
            hashes = {
                row["initial_inputs_sha256"]
                for batch in samples
                for row in batch["rows"]
                if row["prefill"] == prefill
            }
            assert len(hashes) == 1, "Inputs or initial states differed between arms"
            ref = torch.load(folder / f"stock-{prefill}.pt", map_location="cpu")
            result = torch.load(folder / f"candidate-{prefill}.pt", map_location="cpu")
            differences = {}
            for name, want, observed in zip(
                ("attention_output", "conv_state", "ssm_state"), ref, result
            ):
                tol = 0 if name == "conv_state" else 0.06
                torch.testing.assert_close(observed, want, atol=tol, rtol=tol)
                differences[name] = (want.float() - observed.float()).abs().max().item()
            times = {
                arm: [
                    t
                    for batch in samples
                    if batch["arm"] == arm
                    for r in batch["rows"]
                    if r["prefill"] == prefill
                    for t in r["us"]
                ]
                for arm in ("stock", "candidate")
            }
            med = {arm: statistics.median(t) for arm, t in times.items()}
            cases.append(
                {
                    "decodes": 3,
                    "prefill": prefill,
                    "median_us": med,
                    "speedup": med["stock"] / med["candidate"],
                    "max_abs_diff": differences,
                }
            )
        args.out.write_text(
            json.dumps(
                {
                    "scope": (
                        "QwenGatedDeltaNetAttention._forward_core with convolution, "
                        "prep, recurrent and chunk attention using projected inputs "
                        "and live request states with checkpoint export disabled"
                    ),
                    "order": "ABBA",
                    "warmups_per_arm_process": 16,
                    "samples_per_shape_per_arm_process": args.samples,
                    "batches": samples,
                    "cases": cases,
                },
                indent=2,
            )
            + "\n"
        )
        print(json.dumps(cases, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "stock", "candidate", "out"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--arm", choices=("stock", "candidate"))
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.arm:
        worker(args)
    else:
        run(args)
