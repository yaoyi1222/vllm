"""Small fully specified trace with overlapping streams, containment and graph replay."""

import csv
import gzip
import json
import tempfile
from pathlib import Path
import unittest

from analyze_trace import run
from analyze_proton import parse as parse_tree
from capture_edges import one as crop


def event(cat, name, t, dur, *, pid=7, tid=1, args=None):
    return dict(
        ph="X", cat=cat, name=name, ts=t, dur=dur, pid=pid, tid=tid, args=args or {}
    )


def gpu(cat, name, t, d, *, corr=None, ext=None, stream=1, dev=0, graph=0):
    return event(
        cat,
        name,
        t,
        d,
        pid=dev,
        tid=stream,
        args={
            "device": dev,
            "stream": stream,
            "correlation": corr,
            "External id": ext,
            "graph id": graph,
            "bytes": 400 if cat == "gpu_memcpy" else 0,
        },
    )


class TestTrace(unittest.TestCase):
    def test_entire_streams_owners_percentiles_and_host_self(self):
        events = [
            event(
                "user_annotation", "nn.Module: Decoder", 0, 100, args={"External id": 1}
            ),
            event("cpu_op", "aten::mm", 10, 80, args={"External id": 2}),
            event("cpu_op", "aten::add", 20, 20, args={"External id": 3}),
            event(
                "cuda_runtime",
                "cudaLaunchKernel",
                22,
                3,
                args={"correlation": 11, "External id": 3},
            ),
            event("cuda_driver", "cuLaunchKernel", 22.5, 1, args={"correlation": 11}),
            event("cuda_runtime", "cudaGraphLaunch", 60, 2, args={"correlation": 12}),
            gpu("kernel", "k", 27, 10, corr=11, ext=3),
            gpu("kernel", "k", 32, 8, corr=11, stream=2),
            gpu("gpu_memcpy", "Memcpy DtoH", 38, 4, ext=2, stream=3),
            gpu("kernel", "graph op", 50, 5, corr=12, graph=9),
            gpu("gpu_memset", "Memset", 55, 1),
            event(
                "cuda_driver", "cuLaunchKernel", 200, 1, pid=8, args={"correlation": 44}
            ),
            event(
                "cuda_driver", "cuLaunchKernel", 200, 1, pid=9, args={"correlation": 44}
            ),
            gpu("kernel", "ambiguous", 203, 2, corr=44, dev=1),
            event("other_category", "other", 12, 1),
            {
                "ph": "B",
                "cat": "user_annotation",
                "name": "paired",
                "pid": 9,
                "tid": 3,
                "ts": 14,
            },
            {"ph": "E", "pid": 9, "tid": 3, "ts": 16},
            {"ph": "i", "name": "mark", "pid": 7, "tid": 1, "ts": 1},
            {"ph": "X", "cat": "bad", "name": "negative", "ts": 100, "dur": -2},
        ]
        # Complete events are deliberately interleaved by producer, not timestamp.
        events[0], events[7] = events[7], events[0]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            path = base / "trace.json.gz"
            with gzip.open(path, "wt") as f:
                json.dump(
                    {
                        "deviceProperties": [{"name": "Example"}],
                        "baseTimeNanoseconds": 1000000000,
                        "traceEvents": events,
                    },
                    f,
                )
            out = base / "out"
            run(path, out, base, False)

            def rows(name):
                with (out / name).open() as f:
                    return list(csv.DictReader(f))

            cov = json.loads((out / "coverage.json").read_text())
            self.assertEqual(cov["chrome_event_count"], len(events))
            self.assertEqual(cov["timed_event_count"], 16)
            self.assertEqual(cov["issues"]["invalid_timed_event"], 1)
            self.assertEqual(cov["issues"]["paired_begin_end"], 1)
            tab = {r["name"]: r for r in rows("activities.csv")}
            self.assertAlmostEqual(float(tab["aten::mm"]["host_self_sum_us"]), 58)
            self.assertAlmostEqual(float(tab["aten::add"]["host_self_sum_us"]), 17)
            self.assertAlmostEqual(
                float(tab["nn.Module: Decoder"]["host_self_sum_us"]), 20
            )
            self.assertEqual(int(tab["k"]["count"]), 2)
            self.assertAlmostEqual(float(tab["k"]["median_us"]), 9)
            self.assertAlmostEqual(float(tab["k"]["p95_us"]), 9.9)
            links = rows("gpu-attribution.csv")
            self.assertEqual(
                {r["op"] for r in links if r["name"] == "k"}, {"aten::add"}
            )
            self.assertEqual(
                {r["module"] for r in links if r["name"] == "k"}, {"nn.Module: Decoder"}
            )
            self.assertEqual(
                next(r for r in links if r["name"] == "graph op")["op"], ""
            )
            self.assertEqual(
                next(r for r in links if r["name"] == "ambiguous")["corr_state"],
                "ambiguous",
            )
            wall = json.loads((out / "gpu-timeline.json").read_text())
            device = next(
                r
                for r in wall["by_device"]
                if r["device"] == "0" and r["activities"] == "all_gpu_activities"
            )
            self.assertEqual(
                [
                    device[k]
                    for k in (
                        "summed_activity_us",
                        "busy_union_us",
                        "overlap_wall_us",
                        "internal_idle_us",
                        "largest_internal_gap_us",
                    )
                ],
                [28, 21, 7, 8, 8],
            )
            self.assertEqual(device["peak_concurrent_activities"], 2)
            self.assertEqual(len(rows("gpu-gaps.csv")), 1)
            crop(
                path,
                out,
                {
                    "group": "synthetic",
                    "work_start_ns": 1000030000,
                    "work_end_ns": 1000054000,
                },
                base,
            )
            boundary = json.loads((out / "client-boundary.json").read_text())
            self.assertEqual(
                [
                    (
                        d["summed_gpu_us"],
                        d["busy_union_us"],
                        d["overlap_wall_us"],
                        d["idle_inside_client_window_us"],
                    )
                    for d in boundary["gpu"]
                ],
                [(23, 16, 7, 8)],
            )

    def test_step_counts_and_hatchet_metric_scope(self):
        from analyze_trace import STEP, DETAILED_STEP

        self.assertEqual(
            STEP.fullmatch("execute_context_2(19)_generation_3(3)").groups(),
            ("2", "19", "3", "3"),
        )
        self.assertEqual(
            DETAILED_STEP.fullmatch(
                "execute_22_context_2(sq19sk100sqsq5sqsk8)_generation_3(sq3sk3sqsq3sqsk3)"
            ).groups(),
            ("22", "2", "19", "3", "3"),
        )

        def node(name, kids=(), **metrics):
            return {
                "frame": {"name": name, "type": "function"},
                "metrics": metrics,
                "children": list(kids),
            }

        tree = node(
            "ROOT",
            [
                node(
                    "CUDAGraph::replay",
                    [
                        node(
                            "/src/vllm/models/example/model.py:17@forward",
                            [
                                node(
                                    "k",
                                    **{
                                        "time (ns)": 60,
                                        "count": 3,
                                        "device_type": "CUDA",
                                    },
                                )
                            ],
                        )
                    ],
                ),
                node(
                    "<unknown>", **{"time (ns)": 40, "count": 1, "device_type": "CUDA"}
                ),
            ],
        )
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            f = base / "test.hatchet"
            f.write_text(json.dumps([tree, {"CUDA": {"0": {}}}]))
            out = parse_tree(f, base / "out", "synthetic")
            self.assertEqual(out["frame_nodes"], 5)
            self.assertAlmostEqual(out["direct_time_us"], 0.1)
            self.assertAlmostEqual(out["explicit_replay_us"], 0.06)
            self.assertEqual(out["explicit_replay_reported_count"], 3)
            self.assertAlmostEqual(
                out["explicit_replay_model_or_operator_time_pct"], 100
            )
            self.assertAlmostEqual(out["model_or_explicit_operator_time_pct"], 60)


if __name__ == "__main__":
    unittest.main()
