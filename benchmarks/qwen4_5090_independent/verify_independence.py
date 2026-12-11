"""Check each full PR diff and every ordering, including shared source files."""

import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
from pathlib import Path


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--repo", type=Path, required=True)
    cli.add_argument("--attention", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--additional-main", action="append", default=[])
    args = cli.parse_args()
    base = "a7969e711d0c399ab6e652d833873969d54ad5e4"
    main_ref = "b94097132064dde40977bb3fd8d4dc211c30f623"
    heads = {"attention": args.attention, "gdn": "053b2c36b79d370cd9d8c5dbc73ee4773a67cdee",
             "tokenizer": "556a5b1877fdca7c18c5d1e4deca02f23736d882",
             "startup": "8399289281f7bcccde39972e45eb4b70493c16ba"}

    def git(*argv):
        return subprocess.check_output(["git", "-C", str(args.repo), *argv])

    heads = {label: git("rev-parse", ref).decode().strip() for label, ref in heads.items()}
    for left, right in itertools.combinations(heads.values(), 2):
        assert git("merge-base", left, right).decode().strip() == base
    patches = {key: git("diff", base, tip) for key, tip in heads.items()}
    files = sorted({f for tip in heads.values()
                    for f in git("diff", "--name-only", base, tip).decode().splitlines()})
    report = {"official_base": base, "heads": heads, "pairwise_merge_bases": base,
              "tested_trees": {}}
    for start in dict.fromkeys([base, main_ref, *args.additional_main]):
        original = {f: git("show", f"{start}:{f}") for f in files
                    if git("ls-tree", start, "--", f)}
        final_hashes, orders = None, 0
        for order in itertools.permutations(patches):
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                for name, blob in original.items():
                    path = folder / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(blob)
                for key in order:
                    subprocess.run(["git", "apply", "--whitespace=nowarn", "-"],
                                   cwd=folder, input=patches[key], check=True)
                hashes = {f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
                          for f in files if (folder / f).exists()}
                if final_hashes is None:
                    final_hashes = hashes
                if final_hashes != hashes:
                    raise RuntimeError(f"Order-dependent changes for {start}, {order}")
                orders += 1
        report["tested_trees"][start] = {"valid_orders": orders, "final_files": final_hashes}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
