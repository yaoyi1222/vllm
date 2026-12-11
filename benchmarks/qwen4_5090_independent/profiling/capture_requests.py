"""Capture every step of complete agent requests and retain matched client timing."""

import argparse
import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import bench


context = threading.local()
original_http = bench.http


def traced_http(args, path, body=None):
    if path != "/v1/completions" or not getattr(context, "identity", None):
        return original_http(args, path, body)
    headers = {"Content-Type": "application/json", "X-Request-Id": context.identity}
    if context.group:
        headers.update({"X-VLLM-Profile": "1", "X-VLLM-Profile-Group": context.group})
    req = Request(args.base_url + path, data=json.dumps(body, separators=(",", ":")).encode(),
                  headers=headers)
    try:
        resp = urlopen(req, timeout=args.timeout)
    except HTTPError as err:
        raise ValueError(f"HTTP {err.code} {err.read(500)!r}") from err
    context.returned = resp.headers.get("x-request-id")
    return resp


def capture_one(args, turn, identity, group, salt):
    context.identity, context.group, context.returned = identity, group, None
    start_ns, start_perf = time.time_ns(), time.perf_counter_ns()
    result = bench.completion(args, turn, salt, "ids")
    result.update(start_unix_ns=start_ns, start_perf_ns=start_perf,
                  end_perf_ns=time.perf_counter_ns(), end_unix_ns=time.time_ns(),
                  request_id=identity, returned_request_id=context.returned)
    context.identity = None
    if not result["ok"]:
        raise RuntimeError(f"{identity}: {result.get('error')}")
    return result


def trace_files(directory):
    return {str(p.relative_to(directory)) for p in directory.rglob("*")
            if p.is_file() and (".pt.trace.json" in p.name or ".hatchet" in p.name)}


def capture(group, args, work):
    before = trace_files(args.traces)
    with original_http(args, "/start_profile", {"profile_prefix": group}) as response:
        response.read()
    try:
        started_ns = time.time_ns()
        output = work()
        ended_ns = time.time_ns()
    finally:
        with original_http(args, "/stop_profile", {}) as response:
            response.read()
    files = sorted(trace_files(args.traces) - before)
    if not files:
        raise RuntimeError(f"No trace exported for {group}")
    return {"group": group, "work_start_ns": started_ns, "work_end_ns": ended_ns,
            "files": files, "requests": output}


def run_all(args, sessions, concurrency, group=None):
    salt = uuid.uuid4().hex
    def session(entry):
        index, turns = entry
        return [capture_one(args, turn, f"{group or 'control'}-s{index}-t{n}",
                            group, salt) for n, turn in enumerate(turns)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return [r for seq in pool.map(session, enumerate(sessions)) for r in seq]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traces", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--trace", type=Path, default=Path("agent.jsonl"))
    p.add_argument("--mode", choices=["full", "representative", "proton"], default="full")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()
    args.model, args.cache = bench.MODEL, "salt"
    if args.out.exists():
        raise FileExistsError(args.out)
    bench.http = traced_http
    sessions = bench.load_trace(args.trace, args)
    report = {"complete": False, "groups": [], "controls": [],
              "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest()}
    if args.mode == "proton":
        turn = sessions[1][0]
        salt = uuid.uuid4().hex
        for label, output in (("proton-prefill", 1), ("proton-decode", 32)):
            t = bench.Turn(turn.session, turn.turn, turn.ids, output)
            report["groups"].append(capture(label, args, lambda: [
                capture_one(args, t, label, None, salt)]))
            bench.save(args.out, report)
        report["groups"].append(capture("proton-c4-all", args, lambda: run_all(
            args, sessions, 4, "proton-c4-all")))
    elif args.mode == "representative":
        # Compare against the corresponding complete C1 stock traces.
        for index in (1, 2):
            turn = sessions[index][0]
            label = f"c1-s{index}-t0"
            capture_one(args, turn, "warm-" + label, None, uuid.uuid4().hex)
            report["groups"].append(capture(label, args, lambda: [
                capture_one(args, turn, label, label, uuid.uuid4().hex)]))
            bench.save(args.out, report)
            print("Captured", label, len(turn.ids), turn.output, flush=True)
    else:
        # All kernels are warmed ahead of profiling by replaying the same shapes.
        for level in (1, 4):
            begin = time.time_ns()
            rows = run_all(args, sessions, level)
            end = time.time_ns()
            report["controls"].append({"concurrency": level, "elapsed_s": (end - begin) / 1e9,
                                       "requests": rows})
            bench.save(args.out, report)
            print("Uninstrumented", level, round((end - begin) / 1e9, 3), flush=True)
        # Retain a single cache namespace across the eighteen C1 requests.
        salt = uuid.uuid4().hex
        for i, turns in enumerate(sessions):
            for j, turn in enumerate(turns):
                label = f"c1-s{i}-t{j}"
                report["groups"].append(capture(label, args, lambda: [
                    capture_one(args, turn, label, label, salt)]))
                bench.save(args.out, report)
                print("Captured", label, len(turn.ids), turn.output, flush=True)
        # One global window preserves queueing, mixed batches and overlap in C4.
        report["groups"].append(capture("c4-all", args, lambda: run_all(
            args, sessions, 4, "c4-all")))
    report["complete"] = True
    bench.save(args.out, report)
    print("Completed", args.mode, len(report["groups"]), "windows", flush=True)


if __name__ == "__main__":
    main()
