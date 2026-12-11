"""Isolate long prefill and an arriving tool context while three streams decode."""

import argparse
import hashlib
import json
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench import MODEL, http, load_trace, save


def stream(args, turn, budget, ready=None):
    body = {
        "model": MODEL, "prompt": turn.ids, "max_tokens": budget, "seed": 17,
        "temperature": 0, "ignore_eos": True, "return_token_ids": True,
        "cache_salt": uuid.uuid4().hex, "stream": True,
        "stream_options": {"include_usage": True},
    }
    begin = time.perf_counter()
    token_times, ids = [], []
    usage = {}
    done = False
    finish = None
    with http(args, "/v1/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            received = time.perf_counter()
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event["choices"]:
                new_ids = choice.get("token_ids") or []
                if new_ids:
                    token_times.extend([received] * len(new_ids))
                    ids.extend(new_ids)
                    if ready is not None:
                        ready.set()
                finish = choice.get("finish_reason") or finish
    if not (done and finish == "length" and len(ids) == budget
            and usage.get("completion_tokens") == budget
            and usage.get("prompt_tokens") == len(turn.ids)):
        raise RuntimeError(f"Incomplete stream for {turn.session}; usage={usage}")
    return {
        "session": turn.session, "turn": turn.turn, "prompt": len(turn.ids),
        "output": budget, "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "begin": begin, "first": token_times[0], "last": token_times[-1],
        "ttft_ms": 1000 * (token_times[0] - begin), "token_times": token_times,
        "output_hash": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    }


def mixed(args, background, newcomer):
    readiness = [threading.Event() for _ in background]
    with ThreadPoolExecutor(max_workers=len(background)) as pool:
        futures = [pool.submit(stream, args, turn, 512, ready)
                   for turn, ready in zip(background, readiness, strict=True)]
        for ready in readiness:
            if not ready.wait(timeout=args.timeout):
                raise TimeoutError("Background stream did not deliver its first token")
        arrival = stream(args, newcomer, 1)
        streams = [future.result() for future in futures]
    # Verify that the measured arrival overlapped each stream, including
    # strict coverage through the end of the foreground prefill.
    covered = [row["first"] <= arrival["begin"] and row["last"] >= arrival["first"]
               for row in streams]
    if not all(covered):
        raise RuntimeError(f"Insufficient decode overlap: {covered}")
    return {"arrival": arrival, "background": streams, "overlap_verified": covered}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path, default=Path("agent.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--timeout", type=int, default=180)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    first = sorted((s[0] for s in load_trace(args.trace, args)), key=lambda t: len(t.ids))
    background, medium, long = first[:3], first[3], first[-2]
    report = {"trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
              "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "warmup": {}, "rounds": [], "complete": False}
    for i in range(args.rounds + 1):
        # Save one full-shape warmup per server but exclude it from medians.
        row = {"cold": [stream(args, turn, 1) for turn in (medium, long)],
               "mixed": mixed(args, background, medium)}
        if i:
            report["rounds"].append(row)
        else:
            report["warmup"] = row
        save(args.out, report)
        print(i, [round(r["ttft_ms"], 2) for r in row["cold"]],
              round(row["mixed"]["arrival"]["ttft_ms"], 2), flush=True)
    report["medians_ms"] = {
        "cold_34k": statistics.median(r["cold"][0]["ttft_ms"] for r in report["rounds"]),
        "cold_104k": statistics.median(r["cold"][1]["ttft_ms"] for r in report["rounds"]),
        "mixed_34k": statistics.median(r["mixed"]["arrival"]["ttft_ms"] for r in report["rounds"]),
    }
    report["complete"] = True
    save(args.out, report)


if __name__ == "__main__":
    main()
