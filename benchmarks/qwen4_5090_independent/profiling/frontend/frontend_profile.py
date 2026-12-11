"""Diagnostic middleware for the Python frontend of vLLM a7969e71."""

import contextvars
import functools
import gzip
import inspect
import json
import marshal
import os
import re
import socket
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ctx = contextvars.ContextVar("frontend_profile_request", default=None)
_by_core_id = {}
_by_detok_id = {}
_window = None
_installed = False
_valid = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
_measure_paths = {"/v1/completions", "/v1/chat/completions"}
_inflight = set()


def anchor():
    """Bound translation of CLOCK_MONOTONIC to CLOCK_REALTIME with a sandwich."""
    samples = []
    for _ in range(7):
        begin = time.monotonic_ns()
        epoch = time.time_ns()
        end = time.monotonic_ns()
        samples.append((end - begin, (begin + end) // 2, epoch))
    width, mono, epoch = min(samples)
    return {"mono_ns": mono, "epoch_ns": epoch, "sandwich_width_ns": width}


def stamp():
    return time.monotonic_ns(), time.thread_time_ns()


class ThreadProfile:
    """Per-thread call slices; sys.setprofile dispatches only on the owning thread."""

    def __init__(self):
        self.stack = []
        self.depth = {}
        self.stats = {}
        self.keys = {}
        self.clock = 0
        self.last = 0
        self.callback = self._event
        self.prior = None
        self.conflict = None

    def _event(self, frame, event, arg):
        now = time.thread_time_ns()
        elapsed = now - self.last
        self.clock += elapsed
        if self.stack:
            self.stack[-1][2] += elapsed
        if event in ("call", "c_call"):
            if event == "call":
                code = frame.f_code
                key = self.keys.get(code)
                if key is None:
                    key = (code.co_filename, code.co_firstlineno, code.co_qualname)
                    self.keys[code] = key
            else:
                key = (
                    "~",
                    0,
                    (getattr(arg, "__module__", None) or "builtin")
                    + "."
                    + arg.__qualname__,
                )
            self.depth[key] = self.depth.get(key, 0) + 1
            self.stack.append([key, self.clock, 0, event])
        elif self.stack and (
            (event == "return" and self.stack[-1][3] == "call")
            or (event in ("c_return", "c_exception") and self.stack[-1][3] == "c_call")
        ):
            self._pop()
        self.last = time.thread_time_ns()

    def _pop(self):
        key, begin, own, _ = self.stack.pop()
        top = self.depth[key] == 1
        self.depth[key] -= 1
        duration = self.clock - begin
        row = self.stats.setdefault(key, [0, 0, 0, 0, {}])
        row[0] += int(top)
        row[1] += 1
        row[2] += own
        if top:
            row[3] += duration
        if self.stack:
            caller = self.stack[-1][0]
            counts = row[4].setdefault(caller, [0, 0, 0, 0])
            counts[0] += 1
            counts[1] += int(top)
            counts[2] += own
            counts[3] += duration

    def enable(self):
        self.prior = sys.getprofile()
        if self.prior is not None:
            self.conflict = "Existing thread profiler; named operations still collected"
            return
        self.last = time.thread_time_ns()
        sys.setprofile(self.callback)

    def disable(self):
        if self.conflict:
            return
        if sys.getprofile() is self.callback:
            sys.setprofile(None)
        else:
            self.conflict = "Thread profiler replaced during measurement"
        while self.stack:
            self._pop()

    def dump_stats(self, path):
        def seconds(values):
            a, b, t, c = values
            return (a, b, t * 1e-9, c * 1e-9)

        table = {
            key: (*seconds(row[:4]), {k: seconds(v) for k, v in row[4].items()})
            for key, row in self.stats.items()
        }
        with open(path, "wb") as f:
            marshal.dump(table, f)


def linux_clocks():
    proc = Path("/proc")
    if not proc.is_dir():
        return {}
    result = {}
    for comm in proc.glob("[0-9]*/comm"):
        try:
            name = comm.read_text().strip()
            if not ("vllm" in name.lower() or int(comm.parent.name) == os.getpid()):
                continue
            result[comm.parent.name] = {
                "name": name,
                "time_namespace": os.readlink(comm.parent / "ns/time"),
            }
        except OSError:
            pass
    return {
        "boot_id": (proc / "sys/kernel/random/boot_id").read_text().strip(),
        "tasks": result,
    }


class Window:
    def __init__(self, root, group, profile):
        self.group = group
        self.ident = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
        self.directory = root / group / self.ident
        self.start_anchor = anchor()
        self.process_cpu = time.process_time_ns()
        self.loop_cpu = time.thread_time_ns()
        self.loop_tid = threading.get_native_id()
        self.events = []
        self.requests = {}
        self.active = 0
        self.threads = []
        self.loop_profiler = ThreadProfile() if profile else None
        self.other_http_requests = set(_inflight)
        if self.loop_profiler:
            self.loop_profiler.enable()

    def span(self, name, ids, start, stop, cpu_ns=None, **details):
        self.events.append(
            (name, ids, threading.get_native_id(), start, stop, cpu_ns, details)
        )

    def save(self):
        if self.loop_profiler:
            self.loop_profiler.disable()
        summary = {
            "group": self.group,
            "python_profiler": "thread-specific sys.setprofile, thread CPU time",
            "profile_conflict": self.loop_profiler.conflict
            if self.loop_profiler
            else None,
            "window": self.ident,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "loop_tid": self.loop_tid,
            "start_clock": self.start_anchor,
            "end_clock": anchor(),
            "loop_thread_cpu_ns": time.thread_time_ns() - self.loop_cpu,
            "process_cpu_ns": time.process_time_ns() - self.process_cpu,
            "requests": self.requests,
            "other_http_requests": sorted(self.other_http_requests),
            "events_schema": [
                "op",
                "request_ids",
                "native_tid",
                "begin_monotonic_ns",
                "end_monotonic_ns",
                "sync_thread_cpu_ns",
                "args",
            ],
        }

        # Leave the profiled event loop before compressing or sorting results.
        def write():
            summary["linux_clocks"] = linux_clocks()
            self.directory.mkdir(parents=True, exist_ok=False)
            if self.loop_profiler:
                self.loop_profiler.dump_stats(str(self.directory / "event-loop.pstats"))
            for index, (tid, request_id, profile) in enumerate(self.threads):
                profile.dump_stats(str(self.directory / f"worker-{tid}-{index}.pstats"))
            summary["worker_profiles"] = [
                {"tid": tid, "request_id": rid} for tid, rid, _ in self.threads
            ]
            with gzip.open(self.directory / "operations.jsonl.gz", "wt") as file:
                for event in self.events:
                    file.write(json.dumps(event, separators=(",", ":")) + "\n")
            tmp = self.directory / "metadata.partial"
            tmp.write_text(json.dumps(summary, indent=2) + "\n")
            tmp.rename(self.directory / "metadata.json")

        threading.Thread(
            target=write, name="frontend-profile-export", daemon=False
        ).start()


class Request:
    def __init__(self, win, req_id, group, path):
        self.win = win
        self.id = req_id
        self.ids = (req_id,)
        self.active = True
        self.core = set()
        self.detok = set()
        self.info = {
            "path": path,
            "requested_group": group,
            "core_ids": {},
            "first_core_output_ns": None,
            "http_body_bytes_in": 0,
            "http_body_bytes_out": 0,
            "sends": 0,
        }
        win.requests[req_id] = self.info

    def span(self, op, t0, t1, cpu_ns=None, **args):
        self.win.span(op, self.ids, t0, t1, cpu_ns, **args)


def current():
    rec = _ctx.get()
    return rec if rec is not None and rec.active else None


def named(owner, method, label):
    original = getattr(owner, method)
    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def wrapper(*args, **kwargs):
            rec = current()
            if rec is None:
                return await original(*args, **kwargs)
            start = time.monotonic_ns()
            try:
                return await original(*args, **kwargs)
            finally:
                rec.span(label, start, time.monotonic_ns())
    else:

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            rec = current()
            if rec is None:
                return original(*args, **kwargs)
            start, cpu = stamp()
            try:
                return original(*args, **kwargs)
            finally:
                stop, used = stamp()
                rec.span(label, start, stop, used - cpu)

    setattr(owner, method, wrapper)


def install():
    global _installed
    if _installed:
        return
    from pydantic import TypeAdapter
    from starlette.requests import Request as HTTPRequest
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionStreamResponse,
    )
    from vllm.entrypoints.openai.completion import serving as completion_serving
    from vllm.entrypoints.openai.completion.protocol import CompletionStreamResponse
    from vllm.renderers.online_renderer import OnlineRenderer
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.engine.detokenizer import BaseIncrementalDetokenizer
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.engine.output_processor import (
        OutputProcessor,
        RequestOutputCollector,
        RequestState,
    )
    from vllm.v1.serial_utils import MsgpackDecoder

    for owner, method, label in (
        (HTTPRequest, "json", "http.request.json"),
        (TypeAdapter, "validate_python", "pydantic.validate"),
        (OnlineRenderer, "render_completion", "render.completion"),
        (OnlineRenderer, "render_chat", "render.chat"),
        (InputProcessor, "process_inputs", "engine.prepare_inputs"),
        (AsyncLLM, "add_request", "engine.add_request"),
        (AsyncMPClient, "add_request_async", "ipc.send_add_request"),
        (CompletionStreamResponse, "model_dump_json", "completion.serialize_json"),
        (ChatCompletionStreamResponse, "model_dump_json", "chat.serialize_json"),
        (
            completion_serving,
            "_encode_delta_text",
            "completion.serialize_plain_delta_text",
        ),
        (RequestOutputCollector, "get", "queue.await_output"),
    ):
        named(owner, method, label)

    add = OutputProcessor.add_request

    @functools.wraps(add)
    def register(self, request, *args, **kw):
        rec = current()
        if rec is None:
            return add(self, request, *args, **kw)
        start, cpu = stamp()
        result = add(self, request, *args, **kw)
        stop, used = stamp()
        rid = request.request_id
        rec.core.add(rid)
        _by_core_id[rid] = rec
        state = self.request_states[rid]
        if state.detokenizer is not None:
            ident = id(state.detokenizer)
            rec.detok.add(ident)
            _by_detok_id[ident] = rec
        rec.info["core_ids"][rid] = request.external_req_id
        rec.span("output.register_request", start, stop, used - cpu, core_id=rid)
        return result

    OutputProcessor.add_request = register

    def batch_records(outputs):
        return {
            r.id: r for o in outputs if (r := _by_core_id.get(o.request_id)) is not None
        }

    decode = MsgpackDecoder.decode

    @functools.wraps(decode)
    def decode_ipc(self, *args, **kwargs):
        if _window is None:
            return decode(self, *args, **kwargs)
        start, cpu = stamp()
        result = decode(self, *args, **kwargs)
        stop, used = stamp()
        if isinstance(result, EngineCoreOutputs) and (
            records := batch_records(result.outputs)
        ):
            win = next(iter(records.values())).win
            win.span(
                "ipc.deserialize_outputs",
                tuple(records),
                start,
                stop,
                used - cpu,
                core_timestamp=result.timestamp,
                batch_requests=len(result.outputs),
            )
        return result

    MsgpackDecoder.decode = decode_ipc

    process = OutputProcessor.process_outputs

    @functools.wraps(process)
    def batch(self, engine_core_outputs, engine_core_timestamp=None, *args, **kw):
        if _window is None or not (records := batch_records(engine_core_outputs)):
            return process(
                self, engine_core_outputs, engine_core_timestamp, *args, **kw
            )
        core_ts = int(engine_core_timestamp * 1e9) if engine_core_timestamp else None
        for o in engine_core_outputs:
            if (rec := _by_core_id.get(o.request_id)) is None:
                continue
            for e in o.events or ():
                ts = int(e.timestamp * 1e9)
                rec.span("engine." + e.type.name.lower(), ts, ts, core_id=o.request_id)
            if core_ts is not None:
                rec.span(
                    "engine.outputs",
                    core_ts,
                    core_ts,
                    core_id=o.request_id,
                    tokens=len(o.new_token_ids),
                    finish=o.finish_reason.name
                    if o.finish_reason is not None
                    else None,
                )
                if o.new_token_ids and rec.info["first_core_output_ns"] is None:
                    rec.info["first_core_output_ns"] = core_ts
        start, cpu = stamp()
        try:
            return process(
                self, engine_core_outputs, engine_core_timestamp, *args, **kw
            )
        finally:
            stop, used = stamp()
            next(iter(records.values())).win.span(
                "output.process_batch",
                tuple(records),
                start,
                stop,
                used - cpu,
                batch_requests=len(engine_core_outputs),
                core_timestamp_ns=core_ts,
                all_core_ids=[o.request_id for o in engine_core_outputs],
            )

    OutputProcessor.process_outputs = batch

    def instrument_by(owner, method, lookup, label):
        fn = getattr(owner, method)

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            rec = lookup(self) if _window is not None else None
            if rec is None:
                return fn(self, *args, **kwargs)
            start, cpu = stamp()
            try:
                return fn(self, *args, **kwargs)
            finally:
                stop, used = stamp()
                rec.span(label, start, stop, used - cpu)

        setattr(owner, method, wrapper)

    instrument_by(
        BaseIncrementalDetokenizer,
        "update",
        lambda x: _by_detok_id.get(id(x)),
        "output.detokenize_and_stop",
    )
    instrument_by(
        RequestState,
        "make_request_output",
        lambda x: _by_core_id.get(x.request_id),
        "output.build_request_output",
    )
    instrument_by(
        RequestOutputCollector,
        "put",
        lambda x: _by_core_id.get(x.request_id) or current(),
        "queue.put",
    )

    # make_async uses run_in_executor; request ContextVars do not propagate into its worker.
    submit = ThreadPoolExecutor.submit

    @functools.wraps(submit)
    def submit_task(self, fn, /, *args, **kwargs):
        rec = current()
        if rec is None:
            return submit(self, fn, *args, **kwargs)
        submitted = time.monotonic_ns()
        label = getattr(getattr(fn, "func", fn), "__qualname__", type(fn).__name__)

        def execute():
            ctx = _ctx.set(rec)
            pr = ThreadProfile() if rec.win.loop_profiler is not None else None
            start, cpu = stamp()
            if pr:
                pr.enable()
            try:
                return fn(*args, **kwargs)
            finally:
                if pr:
                    pr.disable()
                stop, used = stamp()
                rec.span("executor.queued", submitted, start, callable=label)
                rec.span("executor.run", start, stop, used - cpu, callable=label)
                if pr:
                    rec.win.threads.append((threading.get_native_id(), rec.id, pr))
                _ctx.reset(ctx)

        return submit(self, execute)

    ThreadPoolExecutor.submit = submit_task
    _installed = True


class RequestProfiler:
    def __init__(self, app):
        self.app = app
        self.root = Path(os.environ["VLLM_FRONTEND_PROFILE_DIR"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.profile = os.environ.get("VLLM_FRONTEND_CPROFILE", "1") != "0"
        install()

    async def __call__(self, scope, receive, send):
        global _window
        if scope["type"] != "http" or scope.get("path") not in _measure_paths:
            return await self.app(scope, receive, send)
        start = time.monotonic_ns()
        headers = dict(scope["headers"])
        rid = headers.get(b"x-request-id", b"").decode("ascii", "replace")
        group = (
            headers.get(b"x-vllm-profile-group", b"").decode("ascii", "replace") or rid
        )
        selected = (
            headers.get(b"x-vllm-profile") == b"1"
            and _valid.fullmatch(rid)
            and _valid.fullmatch(group)
        )
        if not selected:
            key = uuid.uuid4().hex
            _inflight.add(key)
            if _window:
                _window.other_http_requests.add(key)
            try:
                return await self.app(scope, receive, send)
            finally:
                _inflight.remove(key)
        if _window is None:
            _window = Window(self.root, group, self.profile)
        win = _window
        if rid in win.requests:
            raise ValueError("Use unique X-Request-Id values for a diagnostic window")
        rec = Request(win, rid, group, scope["path"])
        win.active += 1
        token = _ctx.set(rec)
        rec.info["asgi_entry_ns"] = start

        async def req_recv():
            t = time.monotonic_ns()
            msg = await receive()
            end = time.monotonic_ns()
            size = len(msg.get("body", b""))
            rec.info["http_body_bytes_in"] += size
            rec.span("asgi.receive", t, end, message_type=msg["type"], bytes=size)
            return msg

        async def req_send(msg):
            t = time.monotonic_ns()
            await send(msg)
            end = time.monotonic_ns()
            size = len(msg.get("body", b""))
            kind = msg["type"]
            rec.info["http_body_bytes_out"] += size
            rec.info["sends"] += 1
            if kind == "http.response.start":
                rec.info.update(status=msg["status"], response_start_ns=t)
            elif size and "first_nonempty_body_ns" not in rec.info:
                rec.info["first_nonempty_body_ns"] = end
            rec.span(
                "asgi.send",
                t,
                end,
                message_type=kind,
                bytes=size,
                more_body=msg.get("more_body", False),
            )

        try:
            return await self.app(scope, req_recv, req_send)
        except BaseException as exc:
            rec.info["exception"] = type(exc).__name__
            raise
        finally:
            end = time.monotonic_ns()
            rec.info["asgi_exit_ns"] = end
            rec.span("asgi.request", start, end)
            rec.active = False
            for key in rec.detok:
                _by_detok_id.pop(key, None)
            for key in rec.core:
                _by_core_id.pop(key, None)
            _ctx.reset(token)
            win.active -= 1
            if not win.active:
                _window = None
                win.save()
