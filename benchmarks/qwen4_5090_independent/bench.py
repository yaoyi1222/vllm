#!/usr/bin/env python3
"""Replay independent, ordered sessions against a local vLLM completion server."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid


MODEL = "local-inference-lab/Qwen4-35B-A3B-NVFP4"
REVISION = "ec22828e5c35e505b43c195133deb49a97e1c851"
EOS_IDS = (248046, 248044)  # generation_config.json at REVISION
FORMAT = 1

# Short, independently authored probes used outside the timed trace.
PROBES = (
    ("ledger", "The delivery ledger lists two couriers. Iris carried the green parcel. "
     "Niko carried the orange parcel. The courier who carried the orange parcel was", "niko"),
    ("arithmetic", "Complete the pattern by doubling the number on the left.\n"
     "4 -> 8\n6 -> 12\n9 ->", "18"),
    ("list", "A Python function returns the first item from a nonempty list.\n\n"
     "def first_item(items):\n    return items[", "0"),
)
BACKGROUND = (
    "A maintainer is preparing a change to a small scheduling service. Each job has a "
    "unique name, an integer priority, and a creation time. Jobs with larger priorities "
    "are selected first. If two jobs have the same priority, the older job runs first.",
    "A worker writes the result to disk before marking a job complete. A crash between "
    "these actions can deliver a job twice. The test fixture includes duplicate delivery, "
    "an empty queue, and a job whose first attempt fails while the second succeeds.",
    "The acceptance notes require deterministic ordering. A reviewer should be able to "
    "trace the behavior of each example from the inputs to the observed result. Dates "
    "refer to the same clock and the service performs no work between the stated events.",
    "The operations log covers a morning shift. When the worker restarts, the queue "
    "replays outstanding events in their original order. Completed jobs retain their "
    "result. The queue records attempts separately so that a retry can be audited.",
)
TASKS = (
    "Describe the test cases in an implementation review.",
    "Write a Python function that orders the jobs. Explain the tie breaker.",
    "Outline a retry timeline using two named jobs and concrete timestamps.",
    "Prepare a short handoff for the engineer who will run the next shift.",
    "Write assertions covering an empty queue and equal priorities.",
    "Translate the scheduling and retry rules into concise Chinese.",
    "Describe which state must survive a process restart and give an example.",
    "Draft a small table of input events and their expected outcomes.",
)


def digest(value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def save(path, value):
    tmp = path.with_name(path.name + ".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def http(args, path, body=None):
    data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode() if body is not None else None
    req = Request(args.base_url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
    try:
        return urlopen(req, timeout=args.timeout)
    except HTTPError as exc:
        detail = exc.read(1000).decode(errors="replace")
        raise ValueError(f"{path} HTTP {exc.code}: {detail}") from exc


def get_json(args, path, body=None):
    with http(args, path, body) as resp:
        return json.load(resp)


def tokenize(args, **fields):
    result = get_json(args, "/tokenize", {"model": args.model, "add_special_tokens": False, **fields})
    ids = result["tokens"]
    if len(ids) != result["count"] or not ids:
        raise ValueError("Invalid /tokenize response")
    return ids


@dataclass
class Turn:
    session: str
    turn: int
    ids: list
    output: int
    think_ms: float = 0.0
    expected_cached: int | None = None

    def manifest(self):
        return {"session_id": self.session, "turn": self.turn, "input_tokens": len(self.ids),
                "input_sha256": digest(self.ids), "output_tokens": self.output,
                "think_time_ms": self.think_ms, "expected_cached_tokens": self.expected_cached}


def load_trace(path, args):
    sessions = OrderedDict()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row["session_id"], (str, int)) or isinstance(row["session_id"], bool):
                    raise ValueError("session_id must be a string or integer")
                session = str(row["session_id"])
                index, output = row["turn"], row["output_tokens"]
                if not session or type(index) is not int or type(output) is not int or output < 1:
                    raise ValueError("session_id, integer turn and positive integer output_tokens are required")
                if len(set(row) & {"input_ids", "prompt", "messages"}) != 1:
                    raise ValueError("supply exactly one of input_ids, prompt, messages")
                if "input_ids" in row:
                    ids = row["input_ids"]
                elif "prompt" in row:
                    ids = tokenize(args, prompt=row["prompt"])
                else:
                    fields = {k: row[k] for k in ("messages", "tools", "chat_template_kwargs") if k in row}
                    ids = tokenize(args, **fields)
                if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
                    raise ValueError("invalid input_ids")
                if "input_tokens" in row and row["input_tokens"] != len(ids):
                    raise ValueError("input token count disagrees with trace")
                expected_cached = row.get("expected_cached_tokens")
                if expected_cached is not None and (type(expected_cached) is not int or not 0 <= expected_cached <= len(ids)):
                    raise ValueError("invalid expected_cached_tokens")
                think_ms = float(row.get("think_time_ms", 0))
                if not 0 <= think_ms < float("inf"):
                    raise ValueError("invalid think_time_ms")
                turns = sessions.setdefault(session, [])
                if turns and index <= turns[-1].turn:
                    raise ValueError("turns must be strictly increasing in each session")
                turns.append(Turn(session, index, ids, output, think_ms, expected_cached))
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not sessions:
        raise ValueError(f"No turns in {path}")
    return list(sessions.values())


def diagnostic(args):
    sessions = []
    for i, task in enumerate(TASKS):
        context = " ".join(BACKGROUND[i % len(BACKGROUND):] + BACKGROUND[:i % len(BACKGROUND)])
        heading = tokenize(args, prompt=f"Case {i+1}. Project review.\n")
        passage = tokenize(args, prompt=context + "\n")
        ending = tokenize(args, prompt="\nTask: " + task + "\nAnswer:")
        n = 512 - len(heading) - len(ending)
        if n < 1:
            raise ValueError("Tokenizer cannot produce the 512-token diagnostic")
        body = (passage * (n // len(passage) + 1))[:n]
        sessions.append([Turn(f"diagnostic-{i}", 0, heading + body + ending, 256)])
    return sessions


def built_in_warmup(args):
    return [[Turn(f"warmup-{i}", 0, tokenize(args, prompt=f"Review item {i}: " + BACKGROUND[i % 4]
              + "\nSummarize one requirement:\n"), 32)] for i in range(args.concurrency)]


def manifest(sessions):
    return [t.manifest() for session in sessions for t in session]


def metrics_text(args):
    try:
        with http(args, "/metrics") as resp:
            return resp.read().decode()
    except (OSError, ValueError):
        return ""


COUNTERS = {
    "prefix_cache_queries", "prefix_cache_hits", "external_prefix_cache_hits",
    "spec_decode_num_drafts", "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens",
    "spec_decode_num_verified_tokens",
}
COUNTER_LINE = re.compile(r"^vllm:(\w+)_total(?:\{.*\})?\s+([\d.eE+-]+)(?:\s|$)")


def counters(args):
    values = {}
    for line in metrics_text(args).splitlines():
        match = COUNTER_LINE.match(line)
        if match and match[1] in COUNTERS:
            values[match[1]] = values.get(match[1], 0.0) + float(match[2])
    return values


def capabilities(args):
    schema = get_json(args, "/openapi.json").get("components", {}).get("schemas", {})
    properties = set()
    for name, value in schema.items():
        if name == "CompletionRequest" or name.startswith("CompletionRequest-"):
            properties.update(value.get("properties", {}))
    if args.cache == "salt" and "cache_salt" not in properties:
        raise ValueError("Server does not advertise cache_salt. Use --cache reset on a private server with /reset_prefix_cache.")
    capture = "ids" if "return_token_ids" in properties else "text"
    model = next((m for m in get_json(args, "/v1/models")["data"] if m["id"] == args.model), None)
    if model is None:
        raise ValueError(f"Model ID {args.model!r} is not served at this URL")
    match = re.search(r'^vllm:cache_config_info\{[^\n]*?enable_prefix_caching="([^"]+)"', metrics_text(args), re.M)
    apc = match[1].lower() if match else None
    try:
        version = get_json(args, "/version")
    except (OSError, ValueError):
        version = None
    return capture, {"server_model": model, "vllm_version": version, "prefix_caching_enabled": apc}


def cache_namespace(args):
    if args.cache == "salt":
        return uuid.uuid4().hex
    for attempt in range(4):
        with http(args, "/reset_prefix_cache?reset_external=true", {}) as resp:
            body = resp.read()
        if not body or json.loads(body).get("success") is True:
            return None
        if attempt < 3:
            time.sleep(1)
    raise ValueError("Server did not clear its prefix cache")


def completion(args, turn, salt, capture, fixed=True):
    payload = {"model": args.model, "prompt": turn.ids, "max_tokens": turn.output,
               "temperature": 0, "seed": 17, "ignore_eos": fixed, "n": 1, "echo": False,
               "stream": True, "stream_options": {"include_usage": True}}
    if salt is not None:
        payload["cache_salt"] = salt
    if capture == "ids":
        payload["return_token_ids"] = True
    else:
        payload["stream_options"]["continuous_usage_stats"] = True
    result = {"session_id": turn.session, "turn": turn.turn, "ok": False}
    events, ids, pieces = [], [], []
    final_usage, finish, stop, metrics = {}, None, None, None
    previous_count, first_text_ms, done, timing_known = 0, None, False, True
    started = time.perf_counter()
    try:
        with http(args, "/v1/completions", payload) as resp:
            for raw in resp:
                if not raw.startswith(b"data:"):
                    continue
                elapsed = (time.perf_counter() - started) * 1000
                data = raw[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ValueError(str(chunk["error"])[:500])
                usage = chunk.get("usage") or {}
                if usage:
                    final_usage = usage
                if chunk.get("metrics"):
                    metrics = chunk["metrics"]
                for choice in chunk["choices"]:
                    if choice["index"] != 0:
                        raise ValueError("Unexpected completion choice")
                    text_piece = choice.get("text", "")
                    if text_piece:
                        pieces.append(text_piece)
                        if first_text_ms is None:
                            first_text_ms = elapsed
                    if capture == "ids":
                        delta = choice.get("token_ids") or []
                        ids.extend(delta)
                        count = len(delta)
                    elif "completion_tokens" in usage:
                        count = usage["completion_tokens"] - previous_count
                        if count < 0:
                            raise ValueError("Stream token counter decreased")
                        previous_count += count
                    else:
                        count = None
                        if text_piece:
                            timing_known = False
                    if count or (text_piece and count is None):
                        events.append([round(elapsed, 6), count])
                    if choice.get("finish_reason") is not None:
                        finish, stop = choice["finish_reason"], choice.get("stop_reason")
        duration = time.perf_counter() - started
        n = final_usage.get("completion_tokens")
        if not done or finish not in ("length", "stop") or type(n) is not int or n < 1:
            raise ValueError(f"Incomplete SSE stream: done={done} finish={finish} usage={final_usage}")
        if final_usage.get("prompt_tokens") != len(turn.ids):
            raise ValueError(f"Prompt processed at the wrong length: {final_usage}")
        if fixed and (n != turn.output or finish != "length"):
            raise ValueError(f"Fixed budget truncated: required {turn.output}, got {n}, finish={finish}")
        if capture == "ids" and len(ids) != n:
            raise ValueError(f"Returned {len(ids)} token IDs for usage={n}")
        timed_events = [e for e in events if e[1] is not None and e[1] > 0]
        timing_known = timing_known and sum(e[1] for e in timed_events) == n
        ttft, tpot = None, None
        if timing_known and timed_events:
            ttft, first_count = timed_events[0]
            if n > first_count and timed_events[-1][0] > ttft:
                tpot = (timed_events[-1][0] - ttft) / (n - first_count)
        text_output = "".join(pieces)
        cached = (final_usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        result.update(ok=True, prompt_tokens=len(turn.ids), completion_tokens=n, finish_reason=finish,
                      stop_reason=stop, cached_tokens=cached, elapsed_s=duration, ttft_ms=ttft,
                      first_text_ms=first_text_ms, tpot_ms=tpot,
                      decode_tokens_s=1000/tpot if tpot else None,
                      output_ids=ids if capture == "ids" else None, output_text=text_output,
                      eos_positions=[i for i, t in enumerate(ids) if t in EOS_IDS] if capture == "ids" else None,
                      output_sha256=digest(ids if capture == "ids" else text_output),
                      token_events_ms=events, server_metrics=metrics)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.update(error=str(exc), elapsed_s=time.perf_counter()-started, finish_reason=finish,
                      usage=final_usage, token_events_ms=events, received_ids=len(ids))
    return result


def replay(args, sessions, capture, measure_counters=False):
    salt = cache_namespace(args)
    def session_run(turns):
        records = []
        for t in turns:
            if args.pacing == "recorded" and t.think_ms:
                time.sleep(t.think_ms / 1000)
            records.append(completion(args, t, salt, capture))
            if not records[-1]["ok"]:
                break
        return records

    before = counters(args) if measure_counters else {}
    with ThreadPoolExecutor(max_workers=args.concurrency) as workers:
        start = time.perf_counter()
        records = [row for session_records in workers.map(session_run, sessions) for row in session_records]
        wall = time.perf_counter() - start
    after = counters(args) if measure_counters else {}
    changes = {k: after[k]-before[k] for k in before.keys() & after.keys()}
    valid = len(records) == sum(map(len, sessions)) and all(r["ok"] for r in records)
    output_count = sum(r["completion_tokens"] for r in records if r["ok"])
    def median_metric(key):
        values = [r[key] for r in records if r["ok"] and r.get(key) is not None]
        return statistics.median(values) if values else None
    observed_cached = [r["cached_tokens"] for r in records if r["ok"] and r["cached_tokens"] is not None]
    return {"valid": valid, "wall_s": wall, "output_tokens": output_count,
            "output_tps": output_count/wall if valid else None,
            "median_ttft_ms": median_metric("ttft_ms"), "median_tpot_ms": median_metric("tpot_ms"),
            "median_decode_tokens_s": median_metric("decode_tokens_s"), "salt": salt, "counter_deltas": changes,
            "cached_tokens": sum(observed_cached) if len(observed_cached) == len(records) else None,
            "requests": records}


def run(args):
    capture, server = capabilities(args)
    if args.trace:
        sessions = load_trace(args.trace, args)
    else:
        sessions = diagnostic(args)
    warmup = load_trace(args.warmup_trace, args) if args.warmup_trace else built_in_warmup(args)
    inputs, warm_inputs = manifest(sessions), manifest(warmup)
    if {x["input_sha256"] for x in inputs} & {x["input_sha256"] for x in warm_inputs}:
        raise ValueError("The warmup and measurement traces contain identical prompts")
    maxlen = server["server_model"].get("max_model_len")
    if maxlen:
        for row in inputs + warm_inputs:
            if row["input_tokens"] + row["output_tokens"] > maxlen:
                raise ValueError(f"Context {row['session_id']} turn {row['turn']} needs "
                                 f"{row['input_tokens']+row['output_tokens']} tokens, server limit {maxlen}")
    if args.workload_kind == "tracelab-shapes" and not args.trace:
        raise ValueError("tracelab-shapes requires --trace")
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    hardware = args.gpu_id
    if not hardware and args.base_url.rstrip("/") in ("http://127.0.0.1:8000", "http://localhost:8000"):
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
            if gpu.returncode == 0:
                hardware = gpu.stdout.strip() or None
        except (OSError, subprocess.TimeoutExpired):
            pass
    protocol = {"bench_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "model": args.model, "declared_revision": args.revision, "gpu_id": hardware,
                "capture": capture, "cache": args.cache, "server_prefix_cache": server["prefix_caching_enabled"],
                "server_max_model_len": maxlen,
                "workload_kind": args.workload_kind or ("external" if args.trace else "diagnostic-512x256"),
                "trace_sha256": digest(inputs), "warmup_sha256": digest(warm_inputs),
                "concurrency": args.concurrency, "rounds": args.rounds, "warmups_per_round": args.warmups,
                "pacing": args.pacing, "sampling": {"temperature": 0, "seed": 17, "ignore_eos": True}}
    report = {"format": FORMAT, "protocol": protocol, "server": server, "trace": inputs,
              "warmup_trace": warm_inputs, "checks": [], "warmup": [], "measured": [], "complete": False}
    save(args.out, report)
    salt = cache_namespace(args)
    for name, prompt, answer in PROBES:
        t = Turn(name, 0, tokenize(args, prompt=prompt), 24)
        check = completion(args, t, salt, capture, fixed=False)
        check["input_sha256"] = digest(t.ids)
        check["expected_prefix"] = answer
        check["prefix_match"] = check.get("output_text", "").lstrip().lower().startswith(answer)
        report["checks"].append(check)
    save(args.out, report)
    if any(not c["ok"] for c in report["checks"]):
        raise ValueError(f"Natural-text request failed; details saved in {args.out}")
    for i in range(args.rounds):
        for _ in range(args.warmups):
            warm = replay(args, warmup, capture)
            report["warmup"].append(warm)
            save(args.out, report)
            if not warm["valid"]:
                raise ValueError(f"Warmup failed; details saved in {args.out}")
        measured = replay(args, sessions, capture, measure_counters=True)
        report["measured"].append(measured)
        save(args.out, report)
        if not measured["valid"]:
            raise ValueError(f"Round {i+1} failed; details saved in {args.out}")
        print(f"round={i+1} output_tps={measured['output_tps']:.3f} "
              f"cached_tokens={measured['cached_tokens']} elapsed_s={measured['wall_s']:.3f}", flush=True)
    report["complete"] = True
    save(args.out, report)


def output_diff(before, after):
    if not (before.get("ok") and after.get("ok")):
        return {"match": False, "reason": "invalid response"}
    if before["output_sha256"] == after["output_sha256"] and before["finish_reason"] == after["finish_reason"]:
        return {"match": True}
    result = {"match": False, "finish_reasons": [before["finish_reason"], after["finish_reason"]]}
    a, b = before["output_ids"], after["output_ids"]
    if a is not None and b is not None:
        result["first_different_token"] = next((i for i, (x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
    return result


def compare(args):
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate))
    if a["format"] != FORMAT or b["format"] != FORMAT or not (a["complete"] and b["complete"]):
        raise ValueError("A comparison requires two complete reports in the same format")
    mismatched = sorted(k for k in set(a["protocol"]) | set(b["protocol"]) if a["protocol"].get(k) != b["protocol"].get(k))
    if mismatched:
        raise ValueError("Incompatible A/B protocols: " + ", ".join(mismatched))
    if a["trace"] != b["trace"] or a["warmup_trace"] != b["warmup_trace"]:
        raise ValueError("Trace inputs or warmup inputs differ")
    summary = {}
    for label, report in (("baseline", a), ("candidate", b)):
        r = report["measured"]
        if len(r) != report["protocol"]["rounds"] or not all(x["valid"] for x in r):
            raise ValueError(f"Invalid rounds in {label}")
        summary[label] = {k: statistics.median(x[k] for x in r) if all(x[k] is not None for x in r) else None
                          for k in ("output_tps", "median_ttft_ms", "median_tpot_ms", "median_decode_tokens_s", "cached_tokens")}
        summary[label]["round_output_tps"] = [x["output_tps"] for x in r]
    mismatches = []
    checked = 0
    for index, (ra, rb) in enumerate(zip(a["measured"], b["measured"]), 1):
        for xa, xb in zip(ra["requests"], rb["requests"], strict=True):
            if (xa["session_id"], xa["turn"]) != (xb["session_id"], xb["turn"]):
                raise ValueError("Measured session order differs")
            checked += 1
            diff = output_diff(xa, xb)
            if not diff["match"]:
                mismatches.append({"round": index, "session": xa["session_id"], "turn": xa["turn"], **diff})
    checks = []
    for xa, xb in zip(a["checks"], b["checks"], strict=True):
        if (xa["session_id"], xa["input_sha256"]) != (xb["session_id"], xb["input_sha256"]):
            raise ValueError("Probe inputs differ")
        checks.append({"probe": xa["session_id"], "baseline_prefix_match": xa["prefix_match"],
                       "candidate_prefix_match": xb["prefix_match"], **output_diff(xa, xb)})
    speedup = summary["candidate"]["output_tps"] / summary["baseline"]["output_tps"]
    p = a["protocol"]
    expects_reuse = any((x["expected_cached_tokens"] or 0) > 0 for x in a["trace"])
    reuse_observed = all((r["cached_tokens"] or 0) > 0 or r["counter_deltas"].get("prefix_cache_hits", 0) > 0
                         for report in (a, b) for r in report["measured"])
    coverage = {"three_measured_rounds": p["rounds"] >= 3, "three_warmups_per_round": p["warmups_per_round"] >= 3,
                "device_recorded": bool(p["gpu_id"]), "matched_trace_outputs": not mismatches,
                "matched_probe_outputs": all(x["match"] for x in checks),
                "natural_probe_prefixes_match": all(x["baseline_prefix_match"] and x["candidate_prefix_match"] for x in checks),
                "cache_reuse_observed_when_annotated": not expects_reuse or reuse_observed,
                "no_probe_regression": all(not x["baseline_prefix_match"] or x["candidate_prefix_match"] for x in checks)}
    result = {"metrics": summary, "speedup": speedup, "improvement_pct": 100*(speedup-1),
              "coverage": coverage, "strict_2x_pass": speedup >= 2 and all(coverage.values()),
              "compared_turns": checked, "divergent_turns": mismatches, "quality_probes": checks,
              "capture": p["capture"], "workload_kind": p["workload_kind"]}
    if args.out:
        save(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", default="http://127.0.0.1:8000")
    r.add_argument("--model", default=MODEL)
    r.add_argument("--revision", default=REVISION)
    r.add_argument("--gpu-id", help="Server GPU UUID, name and driver, if the client cannot inspect the server GPU")
    r.add_argument("--trace", type=Path)
    r.add_argument("--warmup-trace", type=Path)
    r.add_argument("--workload-kind", choices=("tracelab-shapes", "natural-text", "external"))
    r.add_argument("--cache", choices=("salt", "reset"), default="salt")
    r.add_argument("--pacing", choices=("closed-loop", "recorded"), default="closed-loop")
    r.add_argument("--rounds", type=positive, default=3)
    r.add_argument("--warmups", type=positive, default=3)
    r.add_argument("--concurrency", type=positive, default=1)
    r.add_argument("--timeout", type=positive, default=1200)
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("baseline", type=Path)
    c.add_argument("candidate", type=Path)
    c.add_argument("--out", type=Path)
    args = p.parse_args()
    try:
        run(args) if args.command == "run" else compare(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(2, f"benchmark: {exc}\n")


if __name__ == "__main__":
    main()
