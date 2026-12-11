"""Build a reproducible, length-preserving TraceLab subset for bench.py."""

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics

from tokenizers import Tokenizer


RELEASE = "https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2"
CORPUS_SHA = "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
BANDS = ((4096, 32768), (32768, 98304), (98304, 196608))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_windows(path):
    # The release interleaves sessions. Only consider three consecutive rounds,
    # including a cold first request and two reproducible cache-reuse requests.
    recent = defaultdict(lambda: deque(maxlen=3))
    best = {}
    eligible = Counter()
    lengths = defaultdict(list)
    session_ids = set()
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            session = row["session_id"]
            session_ids.add(session)
            provider = row["provider"]
            total = row["input_tokens_total"]
            if isinstance(total, int):
                lengths[provider].append(total)
            window = recent[session]
            window.append(row)
            if len(window) < 3:
                continue
            if any(type(r[k]) is not int for r in window for k in (
                "input_tokens_total", "newly_append_tokens", "prefix_tokens",
                "output_tokens", "round_index"
            )):
                continue
            if window[0]["prefix_tokens"] != 0 or not any(
                r["current_tool_result_count"] for r in list(window)[1:]
            ):
                continue
            if any(r["output_tokens"] < 1 or r["newly_append_tokens"] < 1
                   or r["prefix_tokens"] + r["newly_append_tokens"] != r["input_tokens_total"]
                   for r in window):
                continue
            pairs = zip(window, list(window)[1:])
            if any(b["round_index"] != a["round_index"] + 1 or
                   not 0 < b["prefix_tokens"] <= a["input_tokens_total"]
                   for a, b in pairs):
                continue
            peak = max(r["input_tokens_total"] + r["output_tokens"] for r in window)
            band = next((hi for lo, hi in BANDS if lo < peak <= hi), None)
            if band is None:
                continue
            key = (provider, band)
            eligible[key] += 1
            rank = hashlib.sha256(
                f"qwen4-agent-shapes-v1:{session}:{window[0]['round_index']}".encode()
            ).hexdigest()
            if key not in best or rank < best[key][0]:
                best[key] = rank, list(window)
    summary = {p: {"rows_with_input_counts": len(nums), "median_input": statistics.median(nums)}
               for p, nums in lengths.items()}
    return best, eligible, summary, len(session_ids)


def observed_time(row, input_side):
    input_types = {"user_message", "tool_result"}
    output_types = {"tool_call", "text", "reasoning"}
    times = [event["timestamp"] for event in row["timing_events"]
             if event["event_type"] in (input_types if input_side else output_types)
             and event.get("timestamp")]
    if times:
        return max(datetime.fromisoformat(t.replace("Z", "+00:00")) for t in times)
    return None


def build_prompt(row, previous, tokenizer):
    seed = f"{row['session_id']}/{row['round_index']}"
    rng = random.Random(seed)
    prefix = row["prefix_tokens"]
    append_len = row["newly_append_tokens"]
    names = ("cache", "queue", "ledger", "worker", "reader", "journal", "index", "scheduler")
    events = ("queued", "retried", "read", "expired", "committed", "completed")
    header = f"\nTool result for code review {seed}. Examine the following test cases.\n"
    tail = tokenizer.encode("\nReview the failing check above. Explain the code change and its test.\nAssistant:",
                            add_special_tokens=False).ids
    new = tokenizer.encode(header, add_special_tokens=False).ids
    while len(new) < append_len:
        paragraphs = []
        for _ in range(24):
            name = rng.choice(names)
            item = rng.randrange(100_000)
            expect, observe = rng.sample(events, 2)
            paragraphs.append(
                f"File tests/test_{name}.py, case {item}:\n"
                f"def test_{name}_{item}(service):\n"
                f"    value = service.{name}.status({item})\n"
                f"    assert value == {expect!r}\n"
                f"pytest: expected {expect!r}, got {observe!r}.\n"
            )
        new.extend(tokenizer.encode("\n".join(paragraphs), add_special_tokens=False).ids)
    new = new[:max(0, append_len - len(tail))] + tail[-min(append_len, len(tail)):]
    if prefix < len(previous) and new[0] == previous[prefix]:
        new[0] = 198 if previous[prefix] != 198 else 13
    ids = previous[:prefix] + new
    assert len(ids) == row["input_tokens_total"]
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    if sha(args.corpus) != CORPUS_SHA or sha(args.tokenizer) != TOKENIZER_SHA:
        parser.error("input hashes differ from the pinned release or model tokenizer")
    windows, counts, providers, session_count = sample_windows(args.corpus)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = []
    selected_ids = set()
    all_path = args.out_dir / "agent.jsonl"
    with all_path.open("w") as output:
        for key, (_, rows) in sorted(windows.items()):
            provider, upper = key
            session = rows[0]["session_id"]
            if session in selected_ids:
                raise ValueError("Selected sessions overlap; sample disjoint windows before benchmarking")
            selected_ids.add(session)
            previous = []
            last_end = None
            for row in rows:
                ids = build_prompt(row, previous, tokenizer)
                arriving = observed_time(row, True)
                gap = max(0, (arriving-last_end).total_seconds() * 1000) if arriving and last_end else 0
                record = {"session_id": session, "turn": row["round_index"], "input_tokens": len(ids),
                          "output_tokens": row["output_tokens"], "expected_cached_tokens": row["prefix_tokens"],
                          "think_time_ms": round(gap, 3)}
                output.write(json.dumps({**record, "input_ids": ids}, separators=(",", ":")) + "\n")
                metadata.append({**record, "provider": provider, "band_max": upper,
                                 "append_tokens": row["newly_append_tokens"],
                                 "first_input_event_type": row.get("first_input_event_type"),
                                 "tool_results": row["current_tool_result_count"],
                                 "tools": [{"name": t.get("tool_name"), "wall_ms": t.get("tool_wall_latency_ms")}
                                           for t in row["tools"]]})
                previous, last_end = ids, observed_time(row, False)
    report = {"source": RELEASE, "license": "CC BY 4.0", "attribution": "University of Washington SyFI Lab, TraceLab contributors",
              "corpus_sha256": CORPUS_SHA, "model_tokenizer_sha256": TOKENIZER_SHA,
              "workload_sha256": sha(all_path), "raw_sessions": session_count, "providers": providers,
              "selection": "One minimum SHA-256 ranked cold-to-warm consecutive three-round window per provider and peak-length stratum. Both warm prefixes fit the immediately preceding input. At least one tool result. No output limit. Unfilled strata omitted.",
              "selection_ranges": BANDS, "eligible_windows": {f"{p}/{n}": counts[p, n] for p in providers for _, n in BANDS},
              "reconstruction": "Synthetic tokenized code/test outputs. Timing, token counts and target prefix lengths derive from the published records. The response content, cache block identities and agent task success are unobserved.",
              "rows": metadata}
    (args.out_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(metadata)} turns, {len(selected_ids)} sessions; SHA-256 {report['workload_sha256']}")


if __name__ == "__main__":
    main()
