"""Measure a GDN-JIT-cold launch against an otherwise warm FlashInfer cache."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

GDN_MODULE = "gdn_delta_rule_dsl_sm120a_cute_dsl"
GDN_SOURCE = {
    "stock": "3cbb3dd20bf6b3cb2abfd462e7c734600eec64bd34f955563477fa19867e8366",
    "patched": "df5f61efc93c92f30b7476baf404000d1d4787c4a3d462e9833991b5e667a916",
}


def prepare(seed, run):
    dest = run / ".cache" / "flashinfer"
    if dest.is_relative_to(seed):
        raise ValueError("Choose a run directory outside the source cache")
    excluded = []

    def ignore(dirname, names):
        if Path(dirname).name == "cached_ops" and GDN_MODULE in names:
            excluded.append(str(Path(dirname) / GDN_MODULE))
            return [GDN_MODULE]
        return []

    shutil.copytree(seed, dest, ignore=ignore)
    return dest, {
        "seed": str(seed),
        "copied_files": sum(1 for f in dest.rglob("*") if f.is_file()),
        "excluded_modules": excluded,
    }


def file_list(cache):
    return sorted(
        str(p.relative_to(cache))
        for p in cache.glob(f"*/**/cached_ops/{GDN_MODULE}/*.o")
    )


def verify_env(env, dest, expected_variant):
    # The cache-root check requires no visible GPU. Give FlashInfer an explicit
    # target only in this child, so the server still detects its normal SM.
    check_env = {
        **env,
        "CUDA_VISIBLE_DEVICES": "",
        "FLASHINFER_CUDA_ARCH_LIST": "12.0f",
    }
    probe = """
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

import torch
from flashinfer.jit import env

package = importlib.util.find_spec("vllm")
root = Path(next(iter(package.submodule_search_locations)))
source = root / "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
print(json.dumps({
    "cache_root": str(env.FLASHINFER_CACHE_DIR),
    "jit_dir": str(env.FLASHINFER_JIT_DIR),
    "flashinfer_version": importlib.metadata.version("flashinfer-python"),
    "vllm_package": package.origin,
    "gdn_source": str(source),
    "gdn_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "cuda_initialized_in_probe": torch.cuda.is_initialized(),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env=check_env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(result.stdout.splitlines()[-1])
    assert Path(info["cache_root"]).resolve() == dest
    assert Path(info["jit_dir"]).is_relative_to(dest)
    assert not info["cuda_initialized_in_probe"]
    if expected_variant and info["gdn_sha256"] != GDN_SOURCE[expected_variant]:
        raise RuntimeError(f"Expected {expected_variant} GDN source, got {info}")
    return info


def ping(url, timeout):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def load_prompt(path, count):
    if path is None:
        ids = [42] * count
        info = {"prompt_source": "repeated_token_id_42"}
    else:
        with path.open(encoding="utf-8") as source:
            row = json.loads(source.readline())
        supplied = row["input_ids"]
        if not isinstance(supplied, list) or len(supplied) < count:
            raise ValueError(f"Trace first row must supply at least {count} token IDs")
        ids = supplied[:count]
        if not all(type(token) is int and token >= 0 for token in ids):
            raise ValueError("Trace first row contains an invalid input token ID")
        info = {
            "prompt_source": str(path.resolve()),
            "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "trace_session_id": row.get("session_id"),
            "trace_turn": row.get("turn"),
            "trace_first_row_tokens": len(supplied),
        }
    encoded = json.dumps(ids, separators=(",", ":")).encode()
    info.update(
        prompt_tokens=len(ids), prompt_sha256=hashlib.sha256(encoded).hexdigest()
    )
    return ids, info


def consume_log(proc, path, result, start):
    with path.open("w", encoding="utf-8") as out:
        for line in proc.stdout:
            out.write(line)
            out.flush()
            if "Model loading took" in line:
                result.setdefault(
                    "weights_loaded_after_start_s", time.monotonic() - start
                )
            if "Compiling CuTe-DSL kernel" in line and GDN_MODULE in line:
                result["compilations"].append(
                    {
                        "after_start_s": time.monotonic() - start,
                        "kernel": line.split(GDN_MODULE + "/", 1)[-1].strip(),
                    }
                )


def first_token(url, model, prompt_ids, timeout):
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": 1,
            "stream": True,
            "return_token_ids": True,
            "temperature": 0,
            "ignore_eos": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        url + "/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        stamp = None
        output = []
        finish_reason = usage = None
        for line in response:
            if not line.startswith(b"data:"):
                continue
            part = line[5:].strip()
            if part == b"[DONE]":
                break
            data = json.loads(part)
            for choice in data["choices"]:
                if ids := choice.get("token_ids"):
                    stamp = stamp or time.monotonic()
                    output.extend(ids)
                finish_reason = choice.get("finish_reason") or finish_reason
            usage = data.get("usage") or usage
        else:
            raise RuntimeError("SSE ended before [DONE]")
    if stamp is None or len(output) != 1 or finish_reason != "length" or usage is None:
        raise RuntimeError(f"Unexpected generation: {output}, {finish_reason}, {usage}")
    if usage["prompt_tokens"] != len(prompt_ids) or usage["completion_tokens"] != 1:
        raise RuntimeError(f"Unexpected usage: {usage}")
    return stamp, output[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=Path, default=Path.home() / ".cache" / "flashinfer")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--expected-variant", choices=("stock", "patched"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="local-inference-lab/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--trace-prompt", type=Path)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("server", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.prompt_tokens < 1:
        ap.error("--prompt-tokens must be positive")
    prompt_ids, prompt_info = load_prompt(args.trace_prompt, args.prompt_tokens)
    cmd = args.server[1:] if args.server[:1] == ["--"] else args.server
    if not args.prepare_only and not cmd:
        ap.error("Pass the server command after --")
    if not args.prepare_only:
        u = urlsplit(args.base_url)
        with socket.socket() as s:
            if s.connect_ex((u.hostname, u.port or 80)) == 0:
                ap.error("An existing service occupies the measurement port")
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    dest, summary = prepare(args.seed.resolve(), run)
    summary.update(prompt_info)
    env = {**os.environ, "FLASHINFER_WORKSPACE_BASE": str(run)}
    summary.update(verify_env(env, dest, args.expected_variant))
    summary["before_launch_objects"] = file_list(dest)
    assert not summary["before_launch_objects"]
    result_file = run / "measure.json"
    result_file.write_text(json.dumps(summary, indent=2) + "\n")
    if args.prepare_only:
        print(result_file)
        return
    summary.update(command=cmd, compilations=[])
    start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
        bufsize=1,
    )
    reader = threading.Thread(
        target=consume_log, args=(proc, run / "server.log", summary, start), daemon=True
    )
    reader.start()
    try:
        while not ping(args.base_url + "/health", 1):
            if proc.poll() is not None or time.monotonic() - start > args.timeout:
                raise RuntimeError("Server exited or did not become healthy")
            time.sleep(0.2)
        ready = time.monotonic()
        summary["ready_after_start_s"] = ready - start
        summary["ready_objects"] = file_list(dest)
        request_start = time.monotonic()
        stamp, token = first_token(args.base_url, args.model, prompt_ids, args.timeout)
        summary.update(
            first_token_after_start_s=stamp - start,
            first_token_after_ready_s=stamp - ready,
            request_ttft_s=stamp - request_start,
            first_token_id=token,
        )
        summary["after_first_request_objects"] = file_list(dest)
        summary["completed"] = True
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        reader.join(timeout=5)
        result_file.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(result_file)


if __name__ == "__main__":
    main()
