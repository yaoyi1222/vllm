"""Replay captured model outputs through OutputProcessor and the completion SSE generator."""

import argparse
import asyncio
import hashlib
import json
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.inputs import tokens_input
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

from bench_detokenizer import load_requests


def make_samples(samples, return_ids):
    prepared = []
    for core_req, ids, text in samples:
        core_req.external_req_id = core_req.request_id
        core_req.sampling_params.output_kind = RequestOutputKind.DELTA
        core_req.sampling_params.max_tokens = len(ids)
        core_outputs = [
            EngineCoreOutput(
                core_req.request_id,
                [tid],
                finish_reason=FinishReason.LENGTH if i == len(ids) else None,
            )
            for i, tid in enumerate(ids, 1)
        ]
        request = CompletionRequest(
            model="qwen4-replay",
            prompt=core_req.prompt_token_ids,
            max_tokens=len(ids),
            temperature=0,
            seed=17,
            ignore_eos=True,
            stream=True,
            return_token_ids=return_ids,
            stream_options={"include_usage": True},
        )
        prepared.append((core_req, request, core_outputs, text, ids))
    return prepared


async def replay_outputs(processor, queue, core_outputs):
    for output in core_outputs:
        processor.process_outputs([output])
        yield 0, await queue.get()


async def replay(serving, tokenizer, prepared):
    processor = OutputProcessor(tokenizer, collect_stats=False)
    digest = hashlib.sha256()
    cpu_ns = wall_ns = 0
    for core_req, request, core_outputs, expected_text, ids in prepared:
        req_id = core_req.request_id
        engine_inputs = [tokens_input(core_req.prompt_token_ids)]
        metadata = RequestResponseMetadata(request_id=req_id)
        start = time.perf_counter_ns()
        cpu0 = time.thread_time_ns()
        queue = RequestOutputCollector(RequestOutputKind.DELTA, req_id)
        processor.add_request(core_req, None, queue=queue)
        frames = [
            frame
            async for frame in serving.completion_stream_generator(
                request,
                engine_inputs,
                replay_outputs(processor, queue, core_outputs),
                req_id,
                1,
                request.model,
                1,
                tokenizer,
                metadata,
            )
        ]
        cpu_ns += time.thread_time_ns() - cpu0
        wall_ns += time.perf_counter_ns() - start
        assert frames[-1] == "data: [DONE]\n\n"
        chunks = [json.loads(f.removeprefix("data: ")) for f in frames[:-1]]
        choices = [choice for c in chunks for choice in c["choices"]]
        assert "".join(c["text"] for c in choices) == expected_text
        assert chunks[-1]["usage"]["completion_tokens"] == len(ids)
        assert chunks[-1]["usage"]["prompt_tokens"] == len(core_req.prompt_token_ids)
        if request.return_token_ids:
            assert [t for choice in choices for t in choice["token_ids"]] == ids
            assert choices[0]["prompt_token_ids"] == core_req.prompt_token_ids
        digest.update("".join(frames).encode())
    return cpu_ns / 1e6, wall_ns / 1e6, digest.hexdigest()


async def main():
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
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.enable_prompt_tokens_details = True
    serving.enable_force_include_usage = False
    serving.enable_per_request_metrics = False
    serving.enable_log_outputs = False
    serving.system_fingerprint = None
    result = {"variant": args.variant, "requests": len(samples), "modes": {}}
    for mode, return_ids in (("text", False), ("return_token_ids", True)):
        prepared = make_samples(samples, return_ids)
        _, _, expected_digest = await replay(serving, tokenizer, prepared)
        timings = []
        for _ in range(args.repeats):
            cpu_ms, wall_ms, digest = await replay(serving, tokenizer, prepared)
            assert digest == expected_digest
            timings.append({"thread_cpu_ms": cpu_ms, "wall_ms": wall_ms})
        summary = {
            "timings": timings,
            "sse_sha256": digest,
            "median_thread_cpu_ms": statistics.median(
                t["thread_cpu_ms"] for t in timings
            ),
            "median_wall_ms": statistics.median(t["wall_ms"] for t in timings),
        }
        result["modes"][mode] = summary
        print(args.variant, mode, summary["median_thread_cpu_ms"], digest, flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
