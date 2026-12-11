"""Replay generated tokens through the production Python detokenizer on one CPU.

Use a fresh process with PYTHONPATH set to the checkout under test. Inputs are
the trace JSONL and one complete bench.py results JSON from the same workload.
"""

import argparse
import cProfile
import hashlib
import json
import os
import platform
import pstats
import statistics
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm.sampling_params import SamplingParams
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import (
    IncrementalDetokenizer,
    SlowIncrementalDetokenizer,
)


def load_requests(trace, results):
    with trace.open() as source:
        prompts = {
            (row["session_id"], row["turn"]): row for row in map(json.loads, source)
        }
    recorded = json.loads(results.read_bytes())
    assert recorded["complete"] and recorded["measured"][0]["valid"]

    def digest(value):
        encoded = json.dumps(
            value, separators=(",", ":"), sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256(encoded.encode()).hexdigest()

    assert digest(recorded["trace"]) == recorded["protocol"]["trace_sha256"]
    for record in recorded["trace"]:
        assert (
            digest(prompts[record["session_id"], record["turn"]]["input_ids"])
            == record["input_sha256"]
        )
    samples = []
    for row in recorded["measured"][0]["requests"]:
        key = row["session_id"], row["turn"]
        prompt = prompts[key]["input_ids"]
        assert row["ok"] and len(prompt) == row["prompt_tokens"]
        assert len(row["output_ids"]) == row["completion_tokens"]
        req = EngineCoreRequest(
            request_id=str(key),
            prompt_token_ids=prompt,
            mm_features=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        samples.append((req, row["output_ids"], row["output_text"]))
    return samples


def replay(tokenizer, samples):
    dig = hashlib.sha256()
    wall_ns = cpu_ns = 0
    for req, ids, expected_text in samples:
        deltas = []
        wall0 = time.perf_counter_ns()
        cpu0 = time.thread_time_ns()
        decoder = IncrementalDetokenizer.from_new_request(tokenizer, req)
        assert isinstance(decoder, SlowIncrementalDetokenizer)
        for pos, tid in enumerate(ids, 1):
            decoder.update([tid], stop_terminated=False)
            deltas.append(decoder.get_next_output_text(pos == len(ids), delta=True))
        cpu_ns += time.thread_time_ns() - cpu0
        wall_ns += time.perf_counter_ns() - wall0
        assert decoder.output_token_ids == ids
        assert "".join(deltas) == expected_text, req.request_id
        dig.update(json.dumps(deltas, ensure_ascii=False).encode())
    return cpu_ns / 1e6, wall_ns / 1e6, dig.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--variant", required=True)
    args = ap.parse_args()
    tokenizer = get_cached_tokenizer(
        AutoTokenizer.from_pretrained(
            args.model, trust_remote_code=True, local_files_only=True
        )
    )
    samples = load_requests(args.trace, args.results)
    n_tokens = sum(len(ids) for _, ids, _ in samples)
    _, _, expected_digest = replay(tokenizer, samples)
    timings = []
    for _ in range(args.repeats):
        cpu_ms, wall_ms, digest = replay(tokenizer, samples)
        assert digest == expected_digest
        timings.append({"thread_cpu_ms": cpu_ms, "elapsed_ms": wall_ms})
    profiler = cProfile.Profile()
    profiler.runcall(replay, tokenizer, samples)
    profile_rows = [
        {
            "function": key[2],
            "file": Path(key[0]).name,
            "calls": nc,
            "cumulative_ms": ct * 1e3,
        }
        for key, (_, nc, _, ct, _) in pstats.Stats(profiler).stats.items()
        if key[2]
        in (
            "get_added_vocab",
            "get_tokens_to_string",
            "detokenize_incrementally",
            "decode_next",
        )
    ]
    result = {
        "variant": args.variant,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pid": os.getpid(),
        "decoder_source": sys.modules["vllm.v1.engine.detokenizer"].__file__,
        "tokenizer": type(tokenizer).__name__,
        "num_added_tokens": len(tokenizer.get_added_vocab()),
        "num_special_tokens": len(tokenizer.all_special_tokens),
        "model_manifest_sha256": {
            p: hashlib.sha256((args.model / p).read_bytes()).hexdigest()
            for p in (
                "tiktoken.model",
                "tokenization_qwen4.py",
                "tokenizer_config.json",
            )
        },
        "recorded_results_sha256": hashlib.sha256(
            args.results.read_bytes()
        ).hexdigest(),
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "requests": len(samples),
        "output_tokens": n_tokens,
        "streaming_chunk_sha256": expected_digest,
        "timings": timings,
        "profile": profile_rows,
        "median_thread_cpu_ms": statistics.median(t["thread_cpu_ms"] for t in timings),
        "median_wall_ms": statistics.median(t["elapsed_ms"] for t in timings),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(args.variant, result["median_thread_cpu_ms"], expected_digest, flush=True)


if __name__ == "__main__":
    main()
