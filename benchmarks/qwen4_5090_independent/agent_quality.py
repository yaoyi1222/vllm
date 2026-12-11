#!/usr/bin/env python3
"""Score two deterministic code-maintenance tasks through vLLM's chat API."""

import argparse
import ast
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MODEL = "local-inference-lab/Qwen4-35B-A3B-NVFP4"
REVISION = "ec22828e5c35e505b43c195133deb49a97e1c851"
SYSTEM = """You are fixing a small Python library. Inspect the complete source and the failing
test using the two read-only tools. Then give the smallest one-line correction that fixes
the contract, preserving existing names and the surrounding code. Reply with a single JSON
object with these fields: path, before (the old line), after (the replacement line),
examples (a mapping from every example ID to its JSON result), and explanation (one sentence).
Use the string "ValueError" for a raised ValueError. You may request both tools in one turn."""


@dataclass(frozen=True)
class Case:
    name: str
    issue: str
    path: str
    source: str
    test_id: str
    failure: str
    examples: dict
    expected: dict
    before: str
    accepted: tuple


CASES = (
    Case("pagination", "The second page of inventory IDs is empty during a catalogue export.",
         "catalog/paging.py",
         'def page_ids(ids, offset, limit):\n'
         '    """Return up to limit IDs starting at zero-based offset."""\n'
         '    if offset < 0 or limit < 0:\n'
         '        raise ValueError("negative paging parameter")\n'
         '    return ids[offset:limit]\n',
         "tests/test_paging.py::test_second_page",
         'def test_second_page():\n    assert page_ids([10, 20, 30, 40, 50], 2, 2) == [30, 40]\n'
         'AssertionError: observed [], expected [30, 40]',
         {"middle": [[3,5,8,13,21],1,2], "at_end": [[3,5],2,2],
          "zero": [[3,5],1,0], "partial": [[3,5,8],2,9], "negative": [[3],-1,2]},
         {"middle": [5,8], "at_end": [], "zero": [], "partial": [8], "negative": "ValueError"},
         "return ids[offset:limit]", ("return ids[offset:offset + limit]", "return ids[offset:limit + offset]")),
    Case("timetable", "The timetable shows an older slot when a train starts exactly at the query minute.",
         "planning/timetable.py",
         'import bisect\n\n'
         'def active_index(starts, minute):\n'
         '    """Return the last index with start <= minute, or None. Starts are sorted."""\n'
         '    slot = bisect.bisect_left(starts, minute) - 1\n'
         '    return slot if slot >= 0 else None\n',
         "tests/test_timetable.py::test_equal_starts",
         'def test_equal_starts():\n    assert active_index([10, 20, 20, 35], 20) == 2\n'
         'AssertionError: observed 0, expected 2',
         {"before_first": [[10,20,20,35],9], "at_first": [[10,20,20,35],10],
          "duplicate": [[10,20,20,35],20], "between": [[10,20,20,35],22], "empty": [[],10]},
         {"before_first": None, "at_first": 0, "duplicate": 2, "between": 2, "empty": None},
         "slot = bisect.bisect_left(starts, minute) - 1",
         ("slot = bisect.bisect_right(starts, minute) - 1",)),
)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def tool_definitions(case):
    definitions = []
    for name, arg, allowed, description in tool_specs(case):
        definitions.append({"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "required": [arg], "additionalProperties": False,
                           "properties": {arg: {"type": "string", "enum": [allowed]}}}}})
    return definitions


def tool_specs(case):
    return (("read_source", "path", case.path, "Read the complete Python source file."),
            ("read_failure", "test_id", case.test_id, "Read the failing test, observed result and expectation."))


def dispatch(case, name, arguments):
    # Values are looked up in the in-memory fixture, never interpreted as paths or commands.
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else None
    except ValueError:
        args = None
    if name == "read_source" and args == {"path": case.path}:
        return {"path": case.path, "source": case.source}
    if name == "read_failure" and args == {"test_id": case.test_id}:
        return {"test_id": case.test_id, "failure": case.failure}
    return {"error": "Unknown tool or arguments outside this task's fixture."}


def golden_calls(case):
    return [{"id": f"gold-call-{i}", "type": "function",
             "function": {"name": name, "arguments": canonical({arg: value})}}
            for i, (name, arg, value, _) in enumerate(tool_specs(case))]


def add_results(case, calls, messages, events, actor):
    if not isinstance(calls, list) or not 1 <= len(calls) <= 4:
        raise ValueError("Invalid number of tool calls")
    ids = set()
    for call in calls:
        ident = call.get("id")
        if not isinstance(ident, str) or not ident or ident in ids or call.get("type") != "function":
            raise ValueError("Invalid or duplicate tool call ID or type")
        ids.add(ident)
        fn = call["function"]
        result = dispatch(case, fn["name"], fn.get("arguments"))
        events.append({"actor": actor, "raw_call": call, "result": result})
        messages.append({"role": "tool", "tool_call_id": ident, "content": canonical(result)})


def initial_messages(case):
    user = (f"{case.issue}\nSource: {case.path}\nFailing check: {case.test_id}\n"
            f"For the examples field, each value below is the list of positional arguments.\n"
            f"{canonical(case.examples)}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def chat(args, payload):
    request = Request(args.base_url.rstrip("/") + "/v1/chat/completions", data=canonical(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=args.timeout) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(detail)
        except ValueError:
            return exc.code, {"raw_http_body": detail}


def statement(line):
    if not isinstance(line, str) or len(line) > 500:
        return None
    try:
        nodes = ast.parse(line.strip()).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    return ast.dump(nodes[0]) if len(nodes) == 1 else None


def grade(case, content, events, mode, finish):
    # Compare the parsed statement with a small gold set. Model code is never executed.
    body = content.strip() if isinstance(content, str) else ""
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", body, re.DOTALL | re.IGNORECASE)
    if fence:
        body = fence[1]
    try:
        answer = json.loads(body)
    except ValueError:
        answer = None
    fields = answer if isinstance(answer, dict) else {}
    used = {e["raw_call"]["function"]["name"] for e in events if "error" not in e["result"]}
    seen_both = used == {"read_source", "read_failure"}
    accepted = {statement(line) for line in case.accepted}
    gold_examples = case.expected
    reported = fields.get("examples")
    checks = {"final_stop": finish == "stop", "json_object": isinstance(answer, dict),
              "correct_file": fields.get("path") == case.path,
              "correct_old_line": statement(fields.get("before")) == statement(case.before),
              "correct_repair": statement(fields.get("after")) in accepted,
              "boundary_examples": isinstance(reported, dict) and canonical(reported) == canonical(gold_examples),
              "both_sources_present": seen_both, "valid_tool_arguments": all("error" not in e["result"] for e in events)}
    matched = {k: isinstance(reported, dict) and k in reported and canonical(reported[k]) == canonical(v)
               for k,v in gold_examples.items()}
    return {"pass": all(checks.values()), "criteria": checks, "example_matches": matched,
            "model_selected_both_tools": seen_both if mode == "native" else None, "parsed_answer": answer}


def run_case(args, case):
    messages = initial_messages(case)
    log = {"task": case.name, "steps": [], "tool_events": [], "error": None}
    events = log["tool_events"]
    content, finish = None, None
    if args.mode == "golden":
        calls = golden_calls(case)
        messages.append({"role": "assistant", "content": None, "tool_calls": calls})
        add_results(case, calls, messages, events, "fixed-prefix")
    try:
        for _ in range(1 if args.mode == "golden" else args.max_steps):
            payload = {"model": args.model, "messages": list(messages), "tools": tool_definitions(case),
                       "tool_choice": "auto" if args.mode == "native" else "none",
                       "temperature": 0, "seed": 17, "max_tokens": args.max_tokens, "stream": False,
                       "chat_template_kwargs": {"thinking": False}}
            step = {"request": payload}
            log["steps"].append(step)
            start = time.perf_counter()
            status, response = chat(args, payload)
            step.update(http_status=status, response=response, elapsed_s=time.perf_counter()-start)
            if status != 200:
                raise ValueError(f"Chat endpoint returned HTTP {status}")
            choices = response["choices"]
            if len(choices) != 1 or choices[0]["index"] != 0:
                raise ValueError("Expected one chat choice")
            choice = choices[0]
            assistant = choice["message"]
            finish = choice["finish_reason"]
            if assistant.get("role") != "assistant":
                raise ValueError("Expected an assistant message")
            calls = assistant.get("tool_calls")
            if not calls:
                content = assistant.get("content")
                break
            if args.mode != "native" or finish not in ("tool_calls", "stop"):
                raise ValueError("Unexpected or truncated tool request")
            messages.append({"role": "assistant", "content": assistant.get("content"), "tool_calls": calls})
            add_results(case, calls, messages, events, "model")
        else:
            raise ValueError("No final answer within the step budget")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        log["error"] = str(exc)
    log["score"] = grade(case, content, events, args.mode, finish)
    if log["error"]:
        log["score"]["pass"] = False
    return log


def save(path, value):
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(args):
    suite = canonical([SYSTEM, [asdict(case) for case in CASES], [tool_definitions(case) for case in CASES]])
    protocol = {"suite_sha256": hashlib.sha256(suite.encode()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "mode": args.mode,
                "model": args.model, "declared_revision": args.revision, "seed": 17, "temperature": 0,
                "max_tokens": args.max_tokens, "max_steps": args.max_steps, "thinking": False}
    report = {"protocol": protocol, "tasks": [], "complete": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as initial:
        json.dump(report, initial)
    for case in CASES:
        trial = run_case(args, case)
        report["tasks"].append(trial)
        save(args.out, report)
        print(f"{case.name}: {'PASS' if trial['score']['pass'] else 'FAIL'}", flush=True)
    report["complete"] = True
    report["passed"] = sum(task["score"]["pass"] for task in report["tasks"])
    save(args.out, report)
    return report["passed"] == len(CASES)


def compare(paths):
    a, b = (json.loads(p.read_text()) for p in paths)
    if not a["complete"] or not b["complete"] or a["protocol"] != b["protocol"]:
        raise ValueError("Quality reports are incomplete or used different protocols")
    diffs = []
    for x,y in zip(a["tasks"], b["tasks"], strict=True):
        if x["task"] != y["task"]:
            raise ValueError("Task order differs")
        old, new = x["score"], y["score"]
        diffs.append({"task": x["task"], "baseline": old["pass"], "candidate": new["pass"],
                      "criteria_lost": [k for k,v in old["criteria"].items() if v and not new["criteria"][k]]})
    return {"mode": a["protocol"]["mode"], "baseline_passed": a["passed"], "candidate_passed": b["passed"],
            "tasks": diffs, "candidate_passed_all": b["passed"] == len(CASES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    r.add_argument("--base-url", default="http://127.0.0.1:8000")
    r.add_argument("--model", default=MODEL)
    r.add_argument("--revision", default=REVISION)
    r.add_argument("--mode", choices=("native", "golden"), default="native")
    r.add_argument("--max-steps", type=int, default=4)
    r.add_argument("--max-tokens", type=int, default=384)
    r.add_argument("--timeout", type=int, default=180)
    r.add_argument("--out", type=Path, required=True)
    c = commands.add_parser("compare")
    c.add_argument("reports", type=Path, nargs=2, metavar="REPORT")
    args = parser.parse_args()
    try:
        if args.command == "run":
            if min(args.max_steps, args.max_tokens, args.timeout) < 1:
                raise ValueError("Limits must be positive")
            return 0 if run(args) else 1
        print(json.dumps(compare(args.reports), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"quality: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
