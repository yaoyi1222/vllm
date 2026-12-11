"""Fingerprint stop handling, spacing, and UTF-8 streaming with the Qwen4 checkpoint tokenizer."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm.sampling_params import SamplingParams
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import IncrementalDetokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = get_cached_tokenizer(
        AutoTokenizer.from_pretrained(
            args.model, trust_remote_code=True, local_files_only=True
        )
    )
    prompt = tok.encode("Review the tool\u2019s output:\n")

    def encode_bytes(text):
        return [tok.model.encode_single_token(bytes([b])) for b in text.encode()]

    ordinary = tok.encode('edit({"line": 23, "code": "ok"})')
    control_text = "<tool_call><think></think></tool_call>"
    examples = {
        "empty_prompt": ([], ordinary, None, False),
        "adjacent_controls": (prompt, tok.encode(control_text), None, False),
        "literal_controls": (
            prompt,
            tok.encode(control_text, allow_special_tokens=False),
            None,
            False,
        ),
        "utf8_by_byte": (prompt, encode_bytes("处理🙂\n"), None, False),
        "utf8_split_at_prompt_end": (
            [*prompt, *encode_bytes("🙂")[:2]],
            encode_bytes("🙂")[2:],
            None,
            False,
        ),
        "out_of_vocab": (prompt, [len(tok) + 1, -1, *ordinary], None, False),
        "stop_in_output": (prompt, encode_bytes("aENDz"), ["END"], False),
        "stop_on_eos": (prompt, [*ordinary, tok.eos_token_id], None, True),
    }
    checks = []
    for (
        name,
        (prefix, ids, stop, terminal),
    ), skip, spaces, chunk_size, include_stop in itertools.product(
        examples.items(), (False, True), (False, True), (1, 3), (False, True)
    ):
        req = EngineCoreRequest(
            request_id="check",
            prompt_token_ids=prefix,
            mm_features=None,
            sampling_params=SamplingParams(
                skip_special_tokens=skip,
                spaces_between_special_tokens=spaces,
                stop=stop,
                include_stop_str_in_output=include_stop,
            ),
            pooling_params=None,
            arrival_time=0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        detok = IncrementalDetokenizer.from_new_request(tok, req)
        chunks = []
        for pos in range(0, len(ids), chunk_size):
            last = pos + chunk_size >= len(ids)
            hit = detok.update(
                ids[pos : pos + chunk_size], stop_terminated=terminal and last
            )
            chunks.append(
                (hit, detok.get_next_output_text(last or hit is not None, delta=True))
            )
            if hit is not None:
                break
        checks.append(
            (
                name,
                skip,
                spaces,
                chunk_size,
                include_stop,
                chunks,
                detok.output_token_ids,
            )
        )
    digest = hashlib.sha256(json.dumps(checks, ensure_ascii=False).encode()).hexdigest()
    args.out.write_text(json.dumps({"cases": len(checks), "sha256": digest}) + "\n")
    print(len(checks), digest)


if __name__ == "__main__":
    main()
