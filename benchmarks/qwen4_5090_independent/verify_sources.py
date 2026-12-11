"""Match every installed serving module to the source of its measured arm."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--repo", type=Path, required=True)
    cli.add_argument("--results", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    base = "a7969e711d0c399ab6e652d833873969d54ad5e4"
    models = "vllm/model_executor/layers/mamba/"
    modules = {
        "attention": ("vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py",),
        "gdn": (models + "gdn/qwen_gdn_linear_attn.py", models + "ops/causal_conv1d.py"),
        "tokenizer": ("vllm/v1/engine/detokenizer.py", "vllm/tokenizers/detokenizer_utils.py"),
    }
    commits = {"attention": "f869c66b8129f95fa9457b20b6ffb6934f304a50",
               "gdn": "053b2c36b79d370cd9d8c5dbc73ee4773a67cdee",
               "tokenizer": "556a5b1877fdca7c18c5d1e4deca02f23736d882"}
    v2 = "1cdc86742df9cc6631341b43f37113b2b79384fa"
    arms = {"attention": {"attention": commits["attention"]}, "gdn": {"gdn": commits["gdn"]},
            "tokenizer": {"tokenizer": commits["tokenizer"]}, "stock-repeat": {},
            "attention-v2": {"attention": v2}, "stock-long-repeat": {},
            "combined": {**commits, "attention": v2}, "combined-reviewed": commits,
            "combined-reviewed-repeat": commits, "attention-v2-quality": {"attention": v2},
            "scheduler-base": {}, "scheduler-cap2176": {}}
    verified = {}
    for arm, changes in arms.items():
        evidence = args.results / f"{arm}-sha256.txt"
        recorded = dict(reversed(line.split(maxsplit=1)) for line in evidence.read_text().splitlines())
        verified[arm] = {}
        for part, names in modules.items():
            ref = changes.get(part, base)
            for name in names:
                data = subprocess.check_output(["git", "-C", str(args.repo), "show", f"{ref}:{name}"])
                expected = hashlib.sha256(data).hexdigest()
                if recorded.get(name) != expected:
                    raise ValueError(f"{arm}: installed {name} differs from {ref}")
                verified[arm][name] = {"commit": ref, "sha256": expected}
    args.out.write_text(json.dumps(verified, indent=2) + "\n")


if __name__ == "__main__":
    main()
