"""Summarize captured frontend CPU and overlay its operations on a Kineto trace."""

import argparse
import csv
import gzip
import json
import pstats
import re
import shutil
from collections import defaultdict
from pathlib import Path


def open_trace(path, mode):
    if path.suffix == ".gz":
        return gzip.open(path, mode)
    return path.open(mode)


def header(f):
    # PyTorch writes baseTimeNanoseconds before traceEvents. Stream the large
    # event array without constructing the worker trace in memory.
    buf = b""
    marker = re.compile(rb'"traceEvents"\s*:\s*\[')
    while not (match := marker.search(buf)):
        block = f.read(65536)
        if not block or len(buf) > 16777216:
            raise ValueError("Kineto traceEvents header not found")
        buf += block
    first, rest = buf[: match.end()], buf[match.end() :]
    while not rest.strip():
        block = f.read(65536)
        if not block:
            raise ValueError("Truncated Kineto traceEvents array")
        rest += block
    meta = json.loads(first + b"]}")
    return first, rest, meta


def epoch_ns(t, meta):
    a, b = meta["start_clock"], meta["end_clock"]
    diff_a = a["epoch_ns"] - a["mono_ns"]
    diff_b = b["epoch_ns"] - b["mono_ns"]
    # Endpoint offsets also account for slow realtime clock adjustment.
    progress = max(0, min(1, (t - a["mono_ns"]) / max(1, b["mono_ns"] - a["mono_ns"])))
    return t + diff_a + round(progress * (diff_b - diff_a))


def rows(path):
    with gzip.open(path.parent / "operations.jsonl.gz", "rt") as f:
        for line in f:
            yield json.loads(line)


def write_csv(path, fields, records):
    with path.open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fields)
        csv_writer.writeheader()
        csv_writer.writerows(records)


def summary(windows, dest):
    ops = defaultdict(lambda: [0, 0, 0, 0])
    reqs = []
    functions = {}
    coverage = []
    for path, meta in windows:
        window = meta["window"]
        stamps = defaultdict(dict)
        for name, ids, tid, start, end, cpu, args in rows(path):
            # Preserve joint batch membership as a separate row. Do not allocate
            # shared batch time to every participating request.
            owners = ",".join(ids)
            row = ops[(window, owners, name)]
            row[0] += 1
            row[1] += end - start
            if cpu is not None:
                row[2] += cpu
                row[3] += 1
            if len(ids) == 1:
                st = stamps[ids[0]]
                st.setdefault(name, start)
                st.setdefault(name + ".first_end", end)
                st[name + ".last_end"] = end
            if name == "ipc.deserialize_outputs":
                ts = int(args["core_timestamp"] * 1e9)
                for rid in ids:
                    if ts == meta["requests"][rid]["first_core_output_ns"]:
                        stamps[rid]["ipc.first_result_decode_start"] = start
                        stamps[rid]["ipc.first_result_decode_end"] = end
        for rid, r in meta["requests"].items():

            def delta_ms(a, b):
                return None if a is None or b is None else (b - a) / 1e6

            st = stamps[rid]
            entry = r["asgi_entry_ns"]
            first = r["first_core_output_ns"]
            reqs.append(
                {
                    "window": window,
                    "request_id": rid,
                    "internal_ids": ",".join(r["core_ids"]),
                    "status": r.get("status"),
                    "asgi_wall_ms": delta_ms(entry, r["asgi_exit_ns"]),
                    "asgi_to_json_ready_ms": delta_ms(
                        entry, st.get("http.request.json.first_end")
                    ),
                    "asgi_to_render_ready_ms": delta_ms(
                        entry,
                        st.get(
                            "render.completion.first_end",
                            st.get("render.chat.first_end"),
                        ),
                    ),
                    "asgi_to_input_ready_ms": delta_ms(
                        entry, st.get("engine.prepare_inputs.first_end")
                    ),
                    "asgi_to_engine_enqueue_ms": delta_ms(
                        entry, st.get("engine.queued")
                    ),
                    "enqueue_to_schedule_ms": delta_ms(
                        st.get("engine.queued"), st.get("engine.scheduled")
                    ),
                    "schedule_to_first_core_output_ms": delta_ms(
                        st.get("engine.scheduled"), first
                    ),
                    "first_core_to_ipc_decode_start_ms": delta_ms(
                        first, st.get("ipc.first_result_decode_start")
                    ),
                    "ipc_first_decode_ms": delta_ms(
                        st.get("ipc.first_result_decode_start"),
                        st.get("ipc.first_result_decode_end"),
                    ),
                    "first_ipc_decode_to_nonempty_body_ms": delta_ms(
                        st.get("ipc.first_result_decode_end"),
                        r.get("first_nonempty_body_ns"),
                    ),
                    "first_to_last_engine_output_ms": delta_ms(
                        first, st.get("engine.outputs.last_end")
                    ),
                    "asgi_to_first_nonempty_body_ms": delta_ms(
                        entry, r.get("first_nonempty_body_ns")
                    ),
                    "response_body_bytes": r["http_body_bytes_out"],
                    "asgi_send_calls": r["sends"],
                }
            )
        for p in path.parent.glob("*.pstats"):
            scope = "event-loop" if p.name == "event-loop.pstats" else "executor"
            if scope not in functions:
                functions[scope] = pstats.Stats(str(p))
            else:
                functions[scope].add(str(p))
        coverage.append(
            {
                "window": window,
                "requests": list(meta["requests"]),
                "unselected_generations": len(meta["other_http_requests"]),
                "loop_cpu_ms": meta["loop_thread_cpu_ns"] / 1e6,
                "process_cpu_ms": meta["process_cpu_ns"] / 1e6,
                "profile_conflict": meta["profile_conflict"],
                "linux_clocks": meta["linux_clocks"],
                "clock_anchor_width_ns": [
                    meta[k]["sandwich_width_ns"] for k in ("start_clock", "end_clock")
                ],
                "offset_drift_ns": (
                    meta["end_clock"]["epoch_ns"] - meta["end_clock"]["mono_ns"]
                )
                - (meta["start_clock"]["epoch_ns"] - meta["start_clock"]["mono_ns"]),
            }
        )
    write_csv(dest / "requests.csv", list(reqs[0]), reqs)
    write_csv(
        dest / "operations.csv",
        [
            "window",
            "request_ids",
            "operation",
            "count",
            "inclusive_wall_ms",
            "sync_cpu_ms",
            "sync_cpu_calls",
        ],
        (
            {
                "window": w,
                "request_ids": ids,
                "operation": op,
                "count": v[0],
                "inclusive_wall_ms": v[1] / 1e6,
                "sync_cpu_ms": v[2] / 1e6 if v[3] else None,
                "sync_cpu_calls": v[3],
            }
            for (w, ids, op), v in ops.items()
        ),
    )
    for scope, stat in functions.items():
        stat.dump_stats(str(dest / (scope + ".pstats")))
        write_csv(
            dest / (scope + "-functions.csv"),
            [
                "file",
                "line",
                "function",
                "primitive_calls",
                "calls_or_resumes",
                "self_cpu_ms",
                "inclusive_cpu_ms",
            ],
            (
                {
                    "file": file,
                    "line": lineno,
                    "function": func,
                    "primitive_calls": cc,
                    "calls_or_resumes": nc,
                    "self_cpu_ms": tt * 1000,
                    "inclusive_cpu_ms": ct * 1000,
                }
                for (file, lineno, func), (cc, nc, tt, ct, _) in sorted(
                    stat.stats.items(), key=lambda i: -i[1][2]
                )
            ),
        )
    (dest / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")


def merge(windows, worker, outfile):
    if outfile.resolve() == worker.resolve():
        raise ValueError("Use a separate output trace file")
    staged = outfile.with_name(outfile.stem + ".partial" + outfile.suffix)
    try:
        _merge_to(windows, worker, staged)
        staged.replace(outfile)
    finally:
        staged.unlink(missing_ok=True)


def _merge_to(windows, worker, outfile):
    with open_trace(worker, "rb") as src, open_trace(outfile, "wb") as dst:
        prefix, remainder, kineto = header(src)
        if "baseTimeNanoseconds" not in kineto:
            raise ValueError("Missing Kineto epoch anchor")
        base = kineto["baseTimeNanoseconds"]
        dst.write(prefix)
        first = True

        def emit(e):
            nonlocal first
            if not first:
                dst.write(b",")
            first = False
            dst.write(json.dumps(e, separators=(",", ":")).encode())

        track_ids = {}
        for path, meta in windows:
            if kineto.get("host_name") and kineto["host_name"] != meta["hostname"]:
                raise ValueError(
                    f"Host mismatch {kineto['host_name']} vs {meta['hostname']}"
                )
            pid = meta["pid"]
            processes = meta["linux_clocks"].get("tasks", {})
            frontend_ns = processes.get(str(pid), {}).get("time_namespace")
            candidates = [
                int(i)
                for i, proc in processes.items()
                if "enginecor" in proc["name"].lower()
                and proc["time_namespace"] == frontend_ns
            ]
            core = candidates[0] if len(candidates) == 1 else None
            emit(
                {
                    "ph": "M",
                    "name": "process_name",
                    "pid": pid,
                    "tid": 0,
                    "args": {"name": "vLLM API server " + str(pid)},
                }
            )
            for rid in meta["requests"]:
                if rid not in track_ids:
                    track_ids[rid] = 2_000_000 + len(track_ids)
                for owner in (pid, core):
                    if owner is not None:
                        emit(
                            {
                                "ph": "M",
                                "name": "thread_name",
                                "pid": owner,
                                "tid": track_ids[rid],
                                "args": {"name": "Request " + rid},
                            }
                        )
            for op, ids, tid, begin, end, cpu, args in rows(path):
                ts0 = (epoch_ns(begin, meta) - base) / 1000
                ts1 = (epoch_ns(end, meta) - base) / 1000
                e = {
                    "ph": "X" if end > begin else "i",
                    "cat": "vllm.frontend",
                    "name": op,
                    "pid": pid,
                    "tid": tid,
                    "ts": ts0,
                    "args": {
                        "request_ids": ids,
                        "frontend_observer_tid": tid,
                        "synchronous_thread_cpu_us": None
                        if cpu is None
                        else cpu / 1000,
                        **args,
                    },
                }
                if cpu is None and len(ids) == 1:
                    e["tid"] = track_ids[ids[0]]
                if op in (
                    "engine.outputs",
                    "engine.queued",
                    "engine.scheduled",
                    "engine.preempted",
                ):
                    # A shared Linux time namespace establishes that the engine
                    # monotonic stamps use the same origin as the API process.
                    if core is None:
                        continue
                    e["pid"] = core
                if end > begin:
                    e["dur"] = ts1 - ts0
                else:
                    e["s"] = "t"
                emit(e)
        if not first and not remainder.lstrip().startswith(b"]"):
            dst.write(b",")
        dst.write(remainder)
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--windows", type=Path, required=True, help="One profile group directory"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--worker", type=Path, help="Kineto JSON trace for the same group/host"
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    windows = [
        (p, json.loads(p.read_text()))
        for p in sorted(args.windows.glob("*/metadata.json"))
    ]
    if not windows:
        raise ValueError("No complete frontend profile windows")
    summary(windows, args.out)
    if args.worker:
        merge(windows, args.worker, args.out / "combined.trace.json.gz")


if __name__ == "__main__":
    main()
