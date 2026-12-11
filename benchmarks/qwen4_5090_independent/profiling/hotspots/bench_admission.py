"""Intervene on the per-request prefill cap and count the resulting real steps."""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import bench

STEP = re.compile(rb"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
                  rb"(\d+) generation requests, (\d+) generation tokens")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    args = cli.parse_args()
    args.base_url, args.timeout, args.model = "http://127.0.0.1:8000", 1200, bench.MODEL
    args.cache, args.pacing, args.concurrency = "salt", "closed-loop", 4
    sessions = bench.load_trace(Path("agent.jsonl"), args)
    path = Path(f"results/{args.label}-admission.json")
    trace = {"label": args.label, "runs": [], "complete": False}
    with Path(f"results/{args.label}-server.log").open("rb") as log:
        for i in range(4):
            log.seek(0, 2)
            start_offset = log.tell()
            begin = time.time_ns()
            result = bench.replay(args, sessions, "ids")
            end = time.time_ns()
            if not result["valid"] or result["output_tokens"] != 4606:
                raise ValueError("Incomplete agent replay")
            time.sleep(0.4)
            log_bytes = log.read()
            parsed = [tuple(map(int, m.groups())) for m in STEP.finditer(log_bytes)]
            step_rows = sum(prompt + decode for _, _, prompt, _, decode in parsed)
            expected = sum(r["prompt_tokens"] - r["cached_tokens"] + r["completion_tokens"] - 1
                           for r in result["requests"])
            # Retain the scalar counts if an asynchronous logger crosses a boundary.
            row = {"warmup": i == 0, "start_unix_ns": begin, "end_unix_ns": end,
                   "start_log_offset": start_offset, "end_log_offset": log.tell(),
                   "tps": result["output_tps"], "wall_s": result["wall_s"],
                   "ttft_ms": result["median_ttft_ms"], "tpot_ms": result["median_tpot_ms"],
                   "cached": result["cached_tokens"], "scheduled_rows": step_rows,
                   "expected_rows": expected, "steps": len(parsed),
                   "prefill_requests_per_step": dict(Counter(c for _, c, _, _, _ in parsed)),
                   "prefill_steps": sum(c > 0 for _, c, _, _, _ in parsed),
                   "prefill_rows": sum(prompt for _, _, prompt, _, _ in parsed),
                   "multi_prefill_steps": sum(c >= 2 for _, c, _, _, _ in parsed),
                   "multi_prefill_rows": sum(prompt for _, c, prompt, _, _ in parsed if c >= 2),
                   "peak_cache_usage_pct_logged": max((float(m.group(1)) for m in re.finditer(
                       rb"KV cache usage: ([0-9.]+)%", log_bytes)), default=None),
                   "mixed_steps": sum(c > 0 and d > 0 for _, c, _, d, _ in parsed),
                   "requests": result["requests"]}
            trace["runs"].append(row)
            bench.save(path, trace)
            print(i, round(row["tps"], 2), row["prefill_requests_per_step"],
                  step_rows, expected, flush=True)
    trace["complete"] = True
    bench.save(path, trace)


if __name__ == "__main__":
    main()
