"""Summarize full PyTorch/Kineto Chrome traces using bounded reads and disk-backed sorting."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

CPU, SCOPE, PYTHON, RUNTIME, DRIVER, KERNEL, MEMCPY, MEMSET, OTHER = range(1, 10)
HOST = (CPU, SCOPE, PYTHON, RUNTIME, DRIVER)
GPU = (KERNEL, MEMCPY, MEMSET)
CUDA_API = (RUNTIME, DRIVER)
BATCH = 16384
STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
DETAILED_STEP = re.compile(
    r"execute_(\d+)_context_(\d+)\(sq(\d+)sk\d+sqsq\d+sqsk\d+\)"
    r"_generation_(\d+)\(sq(\d+)sk\d+sqsq\d+sqsk\d+\)"
)


class StreamJSON:
    """Stream the traceEvents array without assuming one event per line or sorted timestamps."""

    def __init__(self, stream):
        self.stream = stream
        self.decoder = json.JSONDecoder()
        self.buf = ""
        self.pos = 0
        self.metadata = {}

    def fill(self):
        self.buf = self.buf[self.pos :]
        self.pos = 0
        chunk = self.stream.read(1 << 19)
        self.buf += chunk
        return bool(chunk)

    def peek(self):
        while True:
            while self.pos < len(self.buf) and self.buf[self.pos].isspace():
                self.pos += 1
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if not self.fill():
                return ""

    def eat(self, expected):
        found = self.peek()
        if found != expected:
            raise ValueError(f"Expected {expected!r}, found {found!r}")
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                obj, end = self.decoder.raw_decode(self.buf, self.pos)
                # A scalar number may end exactly at the read boundary and
                # continue in the next chunk. Structured trace events end in }.
                if not isinstance(obj, bool) and isinstance(obj, (int, float)):
                    if end == len(self.buf) or self.buf[end : end + 1] in {
                        "e",
                        "E",
                        ".",
                    }:
                        if self.fill():
                            continue
                        obj, end = self.decoder.raw_decode(self.buf, self.pos)
                self.pos = end
                return obj
            except json.JSONDecodeError:
                if not self.fill():
                    raise

    def array(self):
        self.eat("[")
        if self.peek() != "]":
            while True:
                event = self.value()
                if not isinstance(event, dict):
                    raise ValueError("Chrome trace entry is not an object")
                yield event
                if self.peek() == "]":
                    break
                self.eat(",")
        self.eat("]")

    def __iter__(self):
        if self.peek() == "[":
            yield from self.array()
        else:
            self.eat("{")
            found_events = False
            while self.peek() != "}":
                key = self.value()
                self.eat(":")
                if key == "traceEvents":
                    if found_events:
                        raise ValueError("Duplicate traceEvents")
                    found_events = True
                    yield from self.array()
                else:
                    v = self.value()
                    if key in {
                        "schemaVersion",
                        "deviceProperties",
                        "trace_id",
                        "vllm_version",
                        "vllm_version_tuple",
                        "distributedInfo",
                        "cuda_driver_version",
                        "cuda_runtime_version",
                        "cupti_version",
                        "displayTimeUnit",
                        "baseTimeNanoseconds",
                        "traceName",
                    }:
                        self.metadata[key] = v
                if self.peek() != "}":
                    self.eat(",")
            self.eat("}")
            if not found_events:
                raise ValueError("No traceEvents array")
        if self.peek():
            raise ValueError("Unexpected trailing data in trace")


def classify(category):
    tags = set(category.lower().split(","))
    for kind, choices in (
        (CPU, {"cpu_op"}),
        (PYTHON, {"python_function"}),
        (SCOPE, {"user_annotation"}),
        (RUNTIME, {"cuda_runtime", "hip_runtime"}),
        (DRIVER, {"cuda_driver", "hip_driver"}),
        (KERNEL, {"kernel", "gpu_kernel"}),
        (MEMCPY, {"gpu_memcpy", "memcpy"}),
        (MEMSET, {"gpu_memset", "memset"}),
    ):
        if tags & choices:
            return kind
    return OTHER


def as_id(x):
    return None if x is None or str(x) in {"", "0", "-1"} else str(x)


def json_out(path, obj):
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=".json-", delete=False
    ) as f:
        temporary = Path(f.name)
        try:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def csv_out(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Analysis:
    def __init__(self, db, output):
        self.db = db
        self.output = output
        self.ids = {"": 0}
        self.names = [""]
        self.cats = {}
        self.step_labels = {}
        self.steps = []
        self.phases = Counter()
        self.raw_timed = Counter()
        self.raw_ns = Counter()
        self.issues = Counter()
        self.db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA temp_store=FILE;
            PRAGMA cache_size=-65536;
            CREATE TABLE ev (
                id INTEGER PRIMARY KEY, cat TEXT, kind INTEGER, name INTEGER, pid TEXT, tid TEXT,
                t INTEGER, d INTEGER, ext TEXT, corr TEXT, dev TEXT, stream TEXT, graph INTEGER,
                bytes INTEGER, mod_hint INTEGER
            );
            CREATE TABLE host (
                id INTEGER PRIMARY KEY, parent INTEGER, op INTEGER, scope INTEGER, module INTEGER,
                self INTEGER, step INTEGER
            );
            CREATE TABLE glink (
                id INTEGER PRIMARY KEY, launch INTEGER, op INTEGER, scope INTEGER, module INTEGER,
                method TEXT, corr_state TEXT, graph INTEGER, step INTEGER
            );
            CREATE TABLE step_labels(step INTEGER PRIMARY KEY,phase TEXT);
        """)

    def intern(self, name):
        s = str(name or "")
        idx = self.ids.get(s)
        if idx is None:
            idx = len(self.names)
            self.ids[s] = idx
            self.names.append(s)
        return idx

    def ingest(self, reader):
        batch = []
        outstanding = defaultdict(list)
        n = 0
        for event in reader:
            raw_cat = str(event.get("cat", ""))
            phase = event.get("ph", "")
            self.phases[(phase, raw_cat)] += 1
            if phase in ("B", "E"):
                track = (str(event.get("pid", "")), str(event.get("tid", "")))
                if phase == "B":
                    outstanding[track].append(event)
                    continue
                if not outstanding[track]:
                    self.issues["unmatched_end"] += 1
                    continue
                begin = outstanding[track].pop()
                event = {**begin, "dur": event["ts"] - begin["ts"]}
                self.issues["paired_begin_end"] += 1
                raw_cat = str(event.get("cat", ""))
            elif phase != "X":
                continue
            if "ts" not in event or "dur" not in event or event["dur"] < 0:
                self.issues["invalid_timed_event"] += 1
                continue
            if raw_cat not in self.cats:
                self.cats[raw_cat] = classify(raw_cat)
            kind = self.cats[raw_cat]
            args = event.get("args") or {}
            name = str(event.get("name") or "")
            hint = (
                args.get("Module Hierarchy")
                or args.get("Module hierarchy")
                or args.get("module_hierarchy")
                or args.get("Module hierarchy string")
            )
            if not hint and (
                name.startswith("nn.Module:") or name.startswith("nn.Module::")
            ):
                hint = name
            graph = args.get("graph id", args.get("graph_id", 0))
            pid, tid = str(event.get("pid", "")), str(event.get("tid", ""))
            duration = round(event["dur"] * 1000)
            n += 1
            self.raw_timed[raw_cat] += 1
            self.raw_ns[raw_cat] += duration
            batch.append(
                (
                    n,
                    raw_cat,
                    kind,
                    self.intern(name),
                    pid,
                    tid,
                    round(event["ts"] * 1000),
                    duration,
                    as_id(args.get("External id", args.get("External Id"))),
                    as_id(args.get("correlation", args.get("correlation id"))),
                    str(args.get("device", pid)),
                    str(args.get("stream", tid)),
                    int(as_id(graph) is not None),
                    int(args.get("bytes") or 0),
                    self.intern(hint),
                )
            )
            if len(batch) >= BATCH:
                self.db.executemany(
                    "INSERT INTO ev VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch
                )
                batch.clear()
        if batch:
            self.db.executemany(
                "INSERT INTO ev VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch
            )
        self.issues["unmatched_begin"] += sum(len(s) for s in outstanding.values())
        self.db.executescript(f"""
            CREATE INDEX host_time ON ev(pid,tid,t,d DESC,id) WHERE kind IN {HOST};
            CREATE INDEX dev_time ON ev(dev,t,d) WHERE kind IN {GPU};
            CREATE INDEX api_corr ON ev(corr) WHERE kind IN {CUDA_API} AND corr IS NOT NULL;
            CREATE INDEX cpu_ext ON ev(ext,pid) WHERE kind IN {(CPU, SCOPE, PYTHON)} AND ext IS NOT NULL;
        """)
        self.db.commit()

    def host_nesting(self):
        batch = []
        stack = []
        track = None

        def close():
            end, start, eid, name, op, scope, module, parent, covered, _, step = (
                stack.pop()
            )
            batch.append((eid, parent, op, scope, module, end - start - covered, step))
            if len(batch) == BATCH:
                self.db.executemany("INSERT INTO host VALUES(?,?,?,?,?,?,?)", batch)
                batch.clear()

        query = f"""SELECT pid,tid,t,d,id,kind,name,mod_hint FROM ev WHERE kind IN {HOST}
                    ORDER BY pid,tid,t,d DESC,id"""
        for pid, tid, t, d, eid, kind, name, hint in self.db.execute(query):
            if track != (pid, tid):
                while stack:
                    close()
                track = (pid, tid)
            while stack and stack[-1][0] <= t:
                close()
            end = t + d
            parent = op = scope = module = step = 0
            for i in range(len(stack) - 1, -1, -1):
                p = stack[i]
                if p[0] < end:
                    if p[0] > t:
                        self.issues["crossing_host_interval_pairs"] += 1
                    continue
                parent, op, scope, module = p[2], p[4], p[5], p[6]
                step = p[10]
                p[8] += max(0, end - max(t, p[9]))
                p[9] = max(p[9], end)
                break
            if kind == CPU:
                op = name
            elif kind == SCOPE:
                scope = name
                if name not in self.step_labels:
                    label = self.names[name]
                    simple = STEP.fullmatch(label)
                    detailed = DETAILED_STEP.fullmatch(label)
                    values = tuple(map(int, simple.groups())) if simple else None
                    if detailed:
                        scheduled, *values = map(int, detailed.groups())
                        if scheduled != values[1] + values[3]:
                            self.issues["step_declared_total_mismatch"] += 1
                    self.step_labels[name] = values
                shape = self.step_labels[name]
                if shape is not None:
                    step = eid
                    nr, p, ng, g = shape
                    phase = (
                        "mixed"
                        if p and g
                        else ("prefill" if p else ("decode" if g else "empty"))
                    )
                    self.steps.append(
                        dict(
                            event=eid,
                            pid=pid,
                            tid=tid,
                            start_us=t / 1000,
                            host_duration_us=d / 1000,
                            annotation=self.names[name],
                            phase=phase,
                            context_requests=nr,
                            context_tokens=p,
                            generation_requests=ng,
                            generation_tokens=g,
                            token_rows=p + g,
                        )
                    )
            module = hint or module
            stack.append([end, t, eid, name, op, scope, module, parent, 0, t, step])
        while stack:
            close()
        self.db.executemany("INSERT INTO host VALUES(?,?,?,?,?,?,?)", batch)
        self.db.executemany(
            "INSERT INTO step_labels VALUES(?,?)",
            [(0, "unassigned")] + [(s["event"], s["phase"]) for s in self.steps],
        )
        self.db.commit()

    def attribute_gpu(self):
        # A correlation shared by runtime+driver is safe only for overlapping calls on the same thread.
        self.db.executescript(f"""
          CREATE TABLE cm AS
          SELECT corr, CASE WHEN count(*)=1 OR (count(*)=2 AND count(DISTINCT kind)=2
              AND count(DISTINCT pid)=1 AND count(DISTINCT tid)=1 AND max(t)<=min(t+d))
              THEN coalesce(min(CASE WHEN kind={RUNTIME} THEN id END), min(id)) END launch_id
          FROM ev WHERE kind IN {CUDA_API} AND corr IS NOT NULL GROUP BY corr;
          CREATE UNIQUE INDEX cm_corr ON cm(corr);
          CREATE TABLE xp AS SELECT ext,pid,CASE WHEN count(*)=1 THEN min(id) END eid
            FROM ev WHERE kind IN {(CPU, SCOPE, PYTHON)} AND ext IS NOT NULL GROUP BY ext,pid;
          CREATE UNIQUE INDEX xp_ext ON xp(ext,pid);
          CREATE TABLE xg AS SELECT ext,CASE WHEN count(*)=1 THEN min(eid) END eid
            FROM xp GROUP BY ext;
          CREATE UNIQUE INDEX xg_ext ON xg(ext);
        """)
        # If launch PID is known, external IDs must belong to that PID.
        query = f"""
          SELECT g.id,g.graph,g.corr,cm.corr,l.name,
              gx.op,gx.scope,gx.module,hx.op,hx.scope,hx.module,lh.op,lh.scope,lh.module,
              gx.step,hx.step,lh.step
          FROM ev g
          LEFT JOIN cm ON cm.corr=g.corr LEFT JOIN ev l ON l.id=cm.launch_id
          LEFT JOIN xp p ON p.ext=g.ext AND p.pid=l.pid
          LEFT JOIN xg x ON x.ext=g.ext AND l.pid IS NULL
          LEFT JOIN host gx ON gx.id=coalesce(p.eid,x.eid)
          LEFT JOIN xp h ON h.ext=l.ext AND h.pid=l.pid LEFT JOIN host hx ON hx.id=h.eid
          LEFT JOIN host lh ON lh.id=l.id WHERE g.kind IN {GPU}
        """
        batch = []
        for (
            eid,
            graph,
            corr,
            matched,
            launch,
            go,
            gs,
            gm,
            ho,
            hs,
            hm,
            lo,
            ls,
            lm,
            gst,
            hst,
            lst,
        ) in self.db.execute(query):
            launch = launch or 0
            op, scope, module = 0, gs or hs or ls or 0, gm or hm or lm or 0
            corr_state = (
                "matched"
                if launch
                else (
                    "ambiguous"
                    if matched
                    else ("no matching CUDA API" if corr else "missing correlation")
                )
            )
            graph = int(bool(graph or "graphlaunch" in self.names[launch].lower()))
            if graph:
                method = "CUDA graph replay; enclosing scope only"
                # Neither a replay annotation nor capture metadata establishes the
                # operator identity of an individual kernel in the replay.
            elif go:
                method, op = "GPU External id", go
            elif ho:
                method, op = "CUDA API External id", ho
            elif lo:
                method, op = "CUDA API host nesting", lo
            else:
                method = "enclosing scope only" if (scope or module) else "unattributed"
            # Prefer the step enclosing the current API launch on graph replay.
            step = (lst or gst or hst or 0) if graph else (gst or hst or lst or 0)
            batch.append(
                (eid, launch, op, scope, module, method, corr_state, graph, step)
            )
            if len(batch) >= BATCH:
                self.db.executemany(
                    "INSERT INTO glink VALUES(?,?,?,?,?,?,?,?,?)", batch
                )
                batch.clear()
        self.db.executemany("INSERT INTO glink VALUES(?,?,?,?,?,?,?,?,?)", batch)
        self.db.commit()

    def metrics(self, source, labels, duration, *, extra=""):
        # Pre-count each group to select exact interpolated quantiles in one sorted pass.
        cols = ",".join(labels)
        rows = {}
        for record in self.db.execute(
            f"SELECT {cols},count(*),sum({duration}),max({duration}) {extra} FROM {source} GROUP BY {cols}"
        ):
            key = record[: len(labels)]
            n, total, hi, *rest = record[len(labels) :]
            rows[key] = {
                "count": n,
                "sum_us": total / 1000,
                "max_us": hi / 1000,
                "_pick": {},
                "_extra": rest,
            }
            for p, field in ((0.5, "median_us"), (0.95, "p95_us")):
                rank = (n - 1) * p
                low, high = math.floor(rank), math.ceil(rank)
                picks = rows[key]["_pick"]
                picks.setdefault(low, []).append((field, 1 - (rank - low)))
                if high != low:
                    picks.setdefault(high, []).append((field, rank - low))
        prev, idx = None, -1
        for record in self.db.execute(
            f"SELECT {cols},{duration} FROM {source} ORDER BY {cols},{duration}"
        ):
            key = record[:-1]
            if key != prev:
                prev, idx = key, 0
            else:
                idx += 1
            obj = rows[key]
            for field, multiplier in obj["_pick"].get(idx, ()):
                obj[field] = obj.get(field, 0) + record[-1] * multiplier / 1000
        for r in rows.values():
            del r["_pick"]
        return rows

    def reports(self):
        db = self.db
        category_sum = dict(db.execute("SELECT cat,sum(d) FROM ev GROUP BY cat"))
        gpu_sum = sum(self.raw_ns[c] for c in self.raw_ns if self.cats[c] in GPU)

        def share(micro, denom_ns):
            return 100 * micro * 1000 / denom_ns if denom_ns else None

        base = self.metrics("ev", ("cat", "name"), "d", extra=",sum(bytes)")
        selfdata = self.metrics(
            "ev e JOIN host h ON h.id=e.id", ("e.cat", "e.name"), "h.self"
        )
        host_total = db.execute("SELECT coalesce(sum(self),0) FROM host").fetchone()[0]
        activity = []
        statnames = ["count", "sum_us", "median_us", "p95_us", "max_us"]
        for (cat, nid), vals in base.items():
            mem = vals.pop("_extra")[0]
            row = {
                "category": cat,
                "name": self.names[nid],
                **vals,
                "bytes": mem,
                "transfer_gb_s_of_summed_activity": mem / (1000 * vals["sum_us"])
                if mem and vals["sum_us"] and self.cats[cat] in (MEMCPY, MEMSET)
                else None,
                "share_category_duration_pct": share(vals["sum_us"], category_sum[cat]),
                "share_gpu_activity_duration_pct": share(vals["sum_us"], gpu_sum)
                if self.cats[cat] in GPU
                else None,
            }
            sd = selfdata.get((cat, nid))
            for k in statnames[1:]:
                row["host_self_" + k] = sd[k] if sd else None
            row["share_host_self_pct"] = share(sd["sum_us"], host_total) if sd else None
            activity.append(row)
        activity.sort(key=lambda r: (r["category"], -r["sum_us"], r["name"]))
        fields = [
            "category",
            "name",
            *statnames,
            "share_category_duration_pct",
            "share_gpu_activity_duration_pct",
            "bytes",
            "transfer_gb_s_of_summed_activity",
            *["host_self_" + k for k in statnames[1:]],
            "share_host_self_pct",
        ]
        csv_out(self.output / "activities.csv", activity, fields)
        ops = sorted(
            (r for r in activity if self.cats[r["category"]] in HOST),
            key=lambda r: -r["host_self_sum_us"],
        )
        csv_out(self.output / "host-self.csv", ops, fields)
        gpurows = sorted(
            (r for r in activity if self.cats[r["category"]] in GPU),
            key=lambda r: -r["sum_us"],
        )
        csv_out(self.output / "gpu-activities.csv", gpurows, fields)
        apirows = sorted(
            (r for r in ops if self.cats[r["category"]] in CUDA_API),
            key=lambda r: -r["sum_us"],
        )
        csv_out(self.output / "cuda-api.csv", apirows, fields)

        for labelset, filename in [
            (
                (
                    "e.cat",
                    "e.name",
                    "g.launch",
                    "g.op",
                    "g.scope",
                    "g.module",
                    "g.method",
                    "g.corr_state",
                    "g.graph",
                ),
                "gpu-attribution.csv",
            ),
            (("g.op", "g.scope", "g.module", "g.method", "g.graph"), "gpu-owners.csv"),
        ]:
            grouped = self.metrics(
                "ev e JOIN glink g ON g.id=e.id", labelset, "e.d", extra=",sum(e.bytes)"
            )
            records = []
            normalized = [k.split(".")[-1] for k in labelset]
            for key, values in grouped.items():
                obj = {
                    k: self.names[v]
                    if k in {"name", "launch", "op", "scope", "module"}
                    else v
                    for k, v in zip(normalized, key, strict=True)
                }
                obj["bytes"] = values.pop("_extra")[0]
                obj.update(values)
                obj["share_gpu_activity_duration_pct"] = share(obj["sum_us"], gpu_sum)
                records.append(obj)
            records.sort(key=lambda r: -r["sum_us"])
            csv_out(
                self.output / filename,
                records,
                [*normalized, *statnames, "bytes", "share_gpu_activity_duration_pct"],
            )
        coverage = {}
        for field in ("method", "corr_state", "graph"):
            coverage[field] = {
                str(k): {
                    "count": n,
                    "sum_us": s / 1000,
                    "pct_gpu_sum": share(s / 1000, gpu_sum),
                }
                for k, n, s in db.execute(
                    f"SELECT g.{field},count(*),sum(e.d) FROM glink g JOIN ev e ON e.id=g.id GROUP BY g.{field}"
                )
            }
        coverage["module_hint_or_enclosing_module"] = {
            str(bool(k)): {"count": n, "sum_us": s / 1000}
            for k, n, s in db.execute(
                "SELECT g.module!=0,count(*),sum(e.d) FROM glink g JOIN ev e ON e.id=g.id GROUP BY g.module!=0"
            )
        }
        json_out(self.output / "attribution-coverage.json", coverage)
        sums = {
            c: (n, s)
            for c, n, s in db.execute("SELECT cat,count(*),sum(d) FROM ev GROUP BY cat")
        }
        assert all(sums[c] == (n, self.raw_ns[c]) for c, n in self.raw_timed.items())
        for c, n in self.raw_timed.items():
            assert sum(r["count"] for r in activity if r["category"] == c) == n
        gn, gs = db.execute(
            "SELECT count(*),coalesce(sum(e.d),0) FROM glink g JOIN ev e ON e.id=g.id"
        ).fetchone()
        assert (
            gn == sum(self.raw_timed[c] for c in self.raw_timed if self.cats[c] in GPU)
            and gs == gpu_sum
        )
        assert db.execute("SELECT count(*) FROM host WHERE self<0").fetchone()[0] == 0
        expected_timed = (
            sum(n for (ph, _), n in self.phases.items() if ph == "X")
            + self.issues["paired_begin_end"]
        )
        assert (
            expected_timed
            == sum(self.raw_timed.values()) + self.issues["invalid_timed_event"]
        )
        assert (
            sum(n for (ph, _), n in self.phases.items() if ph == "B")
            == self.issues["paired_begin_end"] + self.issues["unmatched_begin"]
        )
        assert (
            sum(n for (ph, _), n in self.phases.items() if ph == "E")
            == self.issues["paired_begin_end"] + self.issues["unmatched_end"]
        )
        return {
            "timed_event_count": sum(self.raw_timed.values()),
            "gpu_activity_count": gn,
            "gpu_summed_duration_us": gs / 1000,
            "host_self_summed_across_threads_us": host_total / 1000,
            "timed_categories": {
                c: {"count": n, "sum_us": s / 1000}
                for c, (n, s) in sorted(sums.items())
            },
            "phase_category_counts": [
                {"phase": p, "category": c, "count": n}
                for (p, c), n in sorted(self.phases.items())
            ],
            "issues": dict(self.issues),
            "gpu_link_count_and_duration_match": True,
            "category_counts_and_durations_match": True,
            "all_timed_records_accounted": True,
        }

    def step_report(self):
        fields = [
            "event",
            "pid",
            "tid",
            "start_us",
            "host_duration_us",
            "annotation",
            "phase",
            "context_requests",
            "context_tokens",
            "generation_requests",
            "generation_tokens",
            "token_rows",
        ]
        csv_out(self.output / "steps.csv", self.steps, fields)
        sums = {}
        for row in self.steps:
            r = sums.setdefault(row["phase"], Counter())
            r["steps"] += 1
            for field in fields[7:]:
                r[field] += row[field]
        totals = sum(sums.values(), Counter())
        obj = {
            "phase_totals": sums,
            "total": totals,
            "annotation_events": len(self.steps),
        }
        json_out(self.output / "steps.json", obj)
        grouped = self.metrics(
            "ev e JOIN glink g ON g.id=e.id JOIN step_labels sl ON sl.step=g.step",
            ("sl.phase", "e.cat", "e.name"),
            "e.d",
        )
        phase_duration = Counter()
        rows = []
        for (phase, cat, name), values in grouped.items():
            values.pop("_extra")
            phase_duration[phase] += values["sum_us"]
            rows.append(
                dict(phase=phase, category=cat, name=self.names[name], **values)
            )
        for row in rows:
            total = phase_duration[row["phase"]]
            row["share_phase_gpu_duration_pct"] = (
                100 * row["sum_us"] / total if total else None
            )
        rows.sort(key=lambda r: (r["phase"], -r["sum_us"]))
        csv_out(
            self.output / "gpu-by-step-phase.csv",
            rows,
            [
                "phase",
                "category",
                "name",
                "count",
                "sum_us",
                "median_us",
                "p95_us",
                "max_us",
                "share_phase_gpu_duration_pct",
            ],
        )
        assert (
            sum(x["count"] for x in rows)
            == self.db.execute("SELECT count(*) FROM glink").fetchone()[0]
        )

    def timeline(self):
        db = self.db
        result = []
        bounds = db.execute("SELECT min(t),max(t+d) FROM ev").fetchone()
        span = db.execute(
            "SELECT min(t),max(t+d) FROM ev WHERE lower(cat)='trace'"
        ).fetchone()
        db.execute("CREATE TEMP TABLE gaps(device TEXT,start INTEGER,end INTEGER)")
        gap_batch = []
        for (device,) in db.execute(f"SELECT DISTINCT dev FROM ev WHERE kind IN {GPU}"):
            for label, kinds in (("kernels", (KERNEL,)), ("all_gpu_activities", GPU)):
                where = (
                    "dev=? AND kind IN ("
                    + ",".join(str(i) for i in kinds)
                    + ") AND d>0"
                )
                # Store count-by-timestamp first. Same-timestamp starts/ends are
                # simultaneous at this resolution and should create no artificial gaps.
                query = f"""SELECT x,sum(delta) FROM
                  (SELECT t x,1 delta FROM ev WHERE {where} UNION ALL
                   SELECT t+d x,-1 delta FROM ev WHERE {where}) GROUP BY x ORDER BY x"""
                active = busy = overlap = summed = gaps = maxgap = peak = 0
                first = last = None
                for x, delta in db.execute(query, (device, device)):
                    if first is None:
                        first = x
                    if last is not None:
                        dt = x - last
                        summed += active * dt
                        if active:
                            busy += dt
                            if active >= 2:
                                overlap += dt
                        elif dt:
                            gaps += 1
                            maxgap = max(maxgap, dt)
                            if label == "all_gpu_activities":
                                gap_batch.append((device, last, x))
                                if len(gap_batch) >= BATCH:
                                    db.executemany(
                                        "INSERT INTO gaps VALUES (?,?,?)", gap_batch
                                    )
                                    gap_batch.clear()
                    active += delta
                    assert active >= 0
                    peak = max(peak, active)
                    last = x
                assert active == 0
                if first is None:
                    continue
                interval = last - first
                original = db.execute(
                    f"SELECT sum(d) FROM ev WHERE {where}", (device,)
                ).fetchone()[0]
                assert original == summed and busy <= interval and overlap <= busy
                result.append(
                    {
                        "device": device,
                        "activities": label,
                        "first_us": first / 1000,
                        "last_end_us": last / 1000,
                        "first_to_last_us": interval / 1000,
                        "summed_activity_us": summed / 1000,
                        "busy_union_us": busy / 1000,
                        "overlap_wall_us": overlap / 1000,
                        "sum_minus_union_us": (summed - busy) / 1000,
                        "internal_idle_us": (interval - busy) / 1000,
                        "internal_gap_count": gaps,
                        "largest_internal_gap_us": maxgap / 1000,
                        "peak_concurrent_activities": peak,
                        "busy_pct_of_first_to_last": 100 * busy / interval
                        if interval
                        else 0,
                    }
                )
        db.executemany("INSERT INTO gaps VALUES (?,?,?)", gap_batch)
        cols = ["device", "from_us", "to_us", "gap_us"]
        gaps = (
            (dev, t / 1000, end / 1000, (end - t) / 1000)
            for dev, t, end in db.execute("SELECT * FROM gaps ORDER BY end-start DESC")
        )
        csv_out(
            self.output / "gpu-gaps.csv",
            (dict(zip(cols, row, strict=True)) for row in gaps),
            cols,
        )

        def extent(pair):
            return (
                None
                if pair[0] is None
                else {
                    "start_us": pair[0] / 1000,
                    "end_us": pair[1] / 1000,
                    "wall_us": (pair[1] - pair[0]) / 1000,
                }
            )

        return {
            "observed_event_span": extent(bounds),
            "profiler_trace_marker_span": extent(span),
            "by_device": result,
        }


def run(path, output, scratch, keep):
    output.mkdir(parents=True, exist_ok=True)
    version = sqlite3.sqlite_version
    with tempfile.TemporaryDirectory(prefix="kineto-", dir=scratch) as td:
        store = Path(td) / "events.sqlite"
        db = sqlite3.connect(store)
        analysis = Analysis(db, output)
        with path.open("rb") as blob:
            magic = blob.read(2)
            blob.seek(0)
            wrapped = gzip.GzipFile(fileobj=blob) if magic == b"\x1f\x8b" else blob
            with io.TextIOWrapper(wrapped, encoding="utf-8-sig") as text:
                reader = StreamJSON(text)
                analysis.ingest(reader)
                meta = reader.metadata
        print(
            f"{path.name}: ingested {sum(analysis.raw_timed.values()):,} timed events",
            flush=True,
        )
        analysis.host_nesting()
        analysis.attribute_gpu()
        coverage = analysis.reports()
        analysis.step_report()
        wall = analysis.timeline()
        json_out(output / "gpu-timeline.json", wall)
        coverage.update(
            {
                "file": str(path),
                "input_bytes": path.stat().st_size,
                "sqlite": version,
                "metadata": meta,
                "chrome_event_count": sum(analysis.phases.values()),
            }
        )
        with path.open("rb") as f:
            coverage["file_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        json_out(output / "coverage.json", coverage)
        if keep:
            db.execute("CREATE TABLE labels(id INTEGER PRIMARY KEY, name TEXT)")
            db.executemany("INSERT INTO labels VALUES (?,?)", enumerate(analysis.names))
            db.commit()
        db.close()
        if keep:
            import shutil

            shutil.copyfile(store, output / "events.sqlite")
        print(
            f"{path.name}: {coverage['gpu_activity_count']:,} GPU events checked -> {output}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Parent directory for one subdirectory per trace",
    )
    p.add_argument("--scratch", type=Path, help="Temporary database directory")
    p.add_argument("--keep-db", action="store_true")
    args = p.parse_args()
    seen = set()
    for path in args.traces:
        slug = (
            path.name.removesuffix(".gz")
            .removesuffix(".json")
            .removesuffix(".pt.trace")
        )
        if slug in seen:
            raise ValueError(f"Duplicate output stem {slug!r} in this invocation")
        seen.add(slug)
        run(path, args.out / slug, args.scratch, args.keep_db)


if __name__ == "__main__":
    main()
