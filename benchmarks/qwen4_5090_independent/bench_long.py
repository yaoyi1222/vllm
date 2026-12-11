"""Two long, cold TraceLab inputs, with one generated token per request."""

import argparse
import hashlib
import statistics
import time
from pathlib import Path

from bench import load_trace, save
from bench_phases import stream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", type=Path, default=Path("agent.jsonl"))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    starts = sorted((turns[0] for turns in load_trace(args.trace, args)),
                    key=lambda turn: len(turn.ids))[-2:]
    assert [len(t.ids) for t in starts] == [103752, 140170]
    report = {"trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "warmups": [], "pairs": [], "complete": False}
    for i in range(args.rounds + 2):
        # Alternate which context is submitted first. Both are logically cold.
        ordered = starts if i % 2 == 0 else starts[::-1]
        begin = time.perf_counter()
        rows = [stream(args, turn, 1) for turn in ordered]
        elapsed = time.perf_counter() - begin
        if any(r["cached"] != 0 for r in rows):
            raise RuntimeError("Previously cached tokens in a cold request")
        (report["warmups"] if i < 2 else report["pairs"]).append(
            {"elapsed_s": elapsed, "requests": rows})
        save(args.out, report)
    pairs = report["pairs"]
    report["prompt_tokens_s"] = sum(r["prompt"] for p in pairs for r in p["requests"]) / sum(
        p["elapsed_s"] for p in pairs)
    report["median_ttft_ms"] = {
        str(len(turn.ids)): statistics.median(r["ttft_ms"] for p in pairs for r in p["requests"]
                                              if r["session"] == turn.session)
        for turn in starts}
    report["complete"] = True
    save(args.out, report)
    print("Long cold input tokens/s", round(report["prompt_tokens_s"], 2),
          "median TTFT ms", report["median_ttft_ms"], flush=True)


if __name__ == "__main__":
    main()
