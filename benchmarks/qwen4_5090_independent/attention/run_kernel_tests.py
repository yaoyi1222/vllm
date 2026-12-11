"""Run upstream pytest with the candidate installed only in this Python process."""

import argparse
import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys


class KernelOverride(importlib.abc.MetaPathFinder):
    target = "vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton"

    def __init__(self, path):
        self.path = path

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.target:
            return importlib.util.spec_from_file_location(fullname, self.path)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    repo = args.repo.resolve()
    sys.meta_path.insert(0, KernelOverride(candidate))
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import pytest

    extra = ["--collect-only"] if args.collect_only else []
    rc = pytest.main(
        [
            "-q",
            "tests/models/qwen4_exp/test_qsa_reference.py",
            "-k",
            "nvfp4_triton",
            *extra,
        ]
    )
    loaded = sys.modules.get(KernelOverride.target)
    if loaded is not None and Path(loaded.__file__).resolve() != candidate:
        raise RuntimeError(f"Unexpected kernel source: {loaded.__file__}")
    raise SystemExit(rc)
