"""Combine complete trace windows. Per-window tail latencies remain in their CSVs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def family(cat, name):
    lower = name.lower()
    if cat != "kernel":
        return cat
    if "_qsa_nvfp4_splitk_kernel" in lower:
        return "QSA NVFP4 attention"
    if "devicegemmmxfp8" in lower:
        return "CUTLASS MXFP8 dense GEMM"
    if "groupproblemshape" in lower:
        return "CUTLASS grouped GEMM"
    if "s16816gemm" in lower and "bf16" in lower:
        return "BF16 tensor-core GEMM"
    if "deltarule" in lower or "delta_rule" in lower:
        return "Gated Delta Rule kernels"
    if "_hc_" in lower or "hcupgatemix" in lower or "hcdownsilu" in lower:
        return "Hyper-connection kernels"
    if "marlin" in lower:
        return "Marlin GEMM"
    if "mxfp8" in lower and "quant" in lower:
        return "MXFP8 quantization"
    if "gdn" in lower and "conv" in lower:
        return "GDN convolution"
    if "qsa" in lower:
        return "Other QSA kernels"
    return "Other kernels"


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def record(table, key, count, duration):
    table[key][0] += int(count)
    table[key][1] += float(duration)


def table(path, dimensions, values, partition):
    totals = defaultdict(float)
    for key, (_, duration) in values.items():
        totals[key[:partition]] += duration
    with path.open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow([*dimensions, "calls", "sum_ms", "mean_us", "share_of_partition_pct"])
        for key, (count, duration) in sorted(values.items(), key=lambda r: (r[0][:partition], -r[1][1])):
            total = totals[key[:partition]]
            w.writerow([*key, count, round(duration / 1000, 3), round(duration / count, 4) if count else 0,
                        round(100 * duration / total, 4) if total else 0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    ops, phased, families = [defaultdict(lambda: [0, 0.0]) for _ in range(3)]
    summary = {}
    for group in manifest["groups"]:
        level = "C4" if group["group"].startswith("c4-") else "C1"
        s = summary.setdefault(level, defaultdict(float))
        s["requests"] += len(group["requests"])
        s["input_tokens"] += sum(r["prompt_tokens"] for r in group["requests"])
        s["output_tokens"] += sum(r["completion_tokens"] for r in group["requests"])
        s["cached_tokens"] += sum(r["cached_tokens"] for r in group["requests"])
        s["request_window_s"] += (group["work_end_ns"] - group["work_start_ns"]) / 1e9
        for name in group["files"]:
            d = args.analysis / Path(name).name.split(".pt.trace.json")[0]
            coverage = json.loads((d / "coverage.json").read_text())
            if not coverage["all_timed_records_accounted"]:
                raise ValueError(f"Incomplete coverage in {name}")
            s["events"] += coverage["chrome_event_count"]
            s["timed_events"] += coverage["timed_event_count"]
            s["gpu_activities"] += coverage["gpu_activity_count"]
            for r in rows(d / "activities.csv"):
                record(ops, (level, r["category"], r["name"]), r["count"], r["sum_us"])
                if r["category"] == "kernel":
                    s["kernels"] += int(r["count"])
            for r in rows(d / "gpu-by-step-phase.csv"):
                phase, cat, n = r["phase"], r["category"], r["name"]
                record(phased, (level, phase, cat, n), r["count"], r["sum_us"])
                for kind in (phase, "all_phases"):
                    record(families, (level, kind, family(cat, n)), r["count"], r["sum_us"])
            for t in json.loads((d / "gpu-timeline.json").read_text())["by_device"]:
                if t["activities"] == "all_gpu_activities" or t["activities"].startswith("all"):
                    for metric in ("busy_union_us", "summed_activity_us", "internal_idle_us",
                                   "overlap_wall_us", "first_to_last_us"):
                        s[metric] += t[metric]
            st = json.loads((d / "steps.json").read_text())["phase_totals"]
            for phase, values in st.items():
                s["steps_" + phase] += values["steps"]
                s["token_rows_" + phase] += values["token_rows"]
    table(args.out / "all-operations.csv", ("workload", "category", "operation"), ops, 2)
    table(args.out / "gpu-by-phase.csv", ("workload", "phase", "activity", "operation"), phased, 2)
    table(args.out / "gpu-families.csv", ("workload", "phase", "kernel_family"), families, 2)
    (args.out / "coverage-and-time.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
