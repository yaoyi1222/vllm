"""Summarize complete serving replays without pooling unlike workloads."""

import argparse
import itertools
import json
import statistics
from pathlib import Path


def load(directory, filename):
    obj = json.loads((directory / filename).read_text())
    if not obj["complete"]:
        raise ValueError(f"Incomplete report {filename}")
    return obj


def summarize_replay(report):
    rows = report["measured"]
    assert len(rows) == report["protocol"]["rounds"]
    assert all(r["valid"] and len(r["requests"]) == len(report["trace"]) for r in rows)
    metrics = ("output_tps", "median_ttft_ms", "median_tpot_ms", "cached_tokens")
    return {**{k: statistics.median(r[k] for r in rows) for k in metrics},
            "tps_samples": [r["output_tps"] for r in rows],
            "cache_samples": [r["cached_tokens"] for r in rows],
            "outputs": [r["output_tokens"] for r in rows]}


def agreement(lhs, rhs):
    if lhs["protocol"] != rhs["protocol"] or lhs["trace"] != rhs["trace"]:
        raise ValueError("Cannot compare different GPU, traffic or benchmark configurations")
    pairs = zip(lhs["measured"], rhs["measured"], strict=True)
    same = total = 0
    for a, b in pairs:
        for first, second in zip(a["requests"], b["requests"], strict=True):
            assert (first["session_id"], first["turn"]) == (second["session_id"], second["turn"])
            total += 1
            same += (first["output_sha256"], first["finish_reason"]) == (
                second["output_sha256"], second["finish_reason"])
    return [same, total]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    results = {"replays": {}, "phases": {}, "quality": {}, "long_context": {},
               "same_full_output_by_round": {}}
    for level in (1, 4):
        reports = {p.name.rsplit("-", 1)[0]: load(directory, p.name)
                   for p in sorted(directory.glob(f"*-c{level}.json"))}
        results["replays"][f"c{level}"] = {k: summarize_replay(v) for k, v in reports.items()}
        results["same_full_output_by_round"][f"c{level}"] = {
            f"{a} vs {b}": agreement(reports[a], reports[b])
            for a, b in itertools.combinations(reports, 2)
            if a.startswith("stock") or b.startswith("stock")}
    for path in sorted(directory.glob("*-phases.json")):
        obj = load(directory, path.name)
        assert all(all(row["mixed"]["overlap_verified"]) for row in obj["rounds"])
        assert all(sample["cached"] == 0 for row in obj["rounds"]
                   for sample in [*row["cold"], row["mixed"]["arrival"], *row["mixed"]["background"]])
        results["phases"][path.name.removesuffix("-phases.json")] = {
            **obj["medians_ms"], "rounds": len(obj["rounds"]),
            "samples_ms": [[r["cold"][0]["ttft_ms"], r["cold"][1]["ttft_ms"],
                            r["mixed"]["arrival"]["ttft_ms"]] for r in obj["rounds"]]}
    for path in sorted(directory.glob("*-quality.json")):
        obj = load(directory, path.name)
        results["quality"][path.name.removesuffix("-quality.json")] = {
            "passed": obj["passed"],
            "tasks": {t["task"]: t["score"]["criteria"] for t in obj["tasks"]}}
    long_protocol = None
    for path in sorted(directory.glob("*-long.json")):
        obj = load(directory, path.name)
        current = (obj["script_sha256"], obj["trace_sha256"], len(obj["pairs"]))
        if long_protocol is None:
            long_protocol = current
        if current != long_protocol:
            raise ValueError("Incompatible long-context protocols")
        assert all(r["cached"] == 0 and r["output"] == 1
                   for pair in obj["pairs"] for r in pair["requests"])
        results["long_context"][path.name.removesuffix("-long.json")] = {
            "prompt_tokens_s": obj["prompt_tokens_s"], "median_ttft_ms": obj["median_ttft_ms"],
            "samples": len(obj["pairs"])}
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
