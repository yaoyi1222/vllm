"""Verify the six launches and aggregate the paired GDN-cache-cold result."""

import argparse
import json
import statistics
from pathlib import Path


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    cases = ("stock-A1", "patched-B1", "patched-B2", "stock-A2", "stock-control", "patched-control")
    hashes, prompt_hashes, seeds, rows = {}, {}, set(), {}
    for name in cases:
        item = json.loads((args.root / name / "measure.json").read_text())
        assert item["completed"] and not item["before_launch_objects"]
        variant = name.split("-")[0]
        hashes.setdefault(variant, item["gdn_sha256"])
        assert hashes[variant] == item["gdn_sha256"]
        prompt_hashes.setdefault(item["prompt_tokens"], item["prompt_sha256"])
        assert prompt_hashes[item["prompt_tokens"]] == item["prompt_sha256"]
        seeds.add(item["copied_files"])
        ready, after = map(set, (item["ready_objects"], item["after_first_request_objects"]))
        if not ready <= after:
            raise ValueError(f"{name} lost a compiled object by the first token")
        rows[name] = {k: item.get(k) for k in ("weights_loaded_after_start_s", "ready_after_start_s",
            "first_token_after_start_s", "request_ttft_s", "first_token_id", "prompt_tokens")}
        rows[name].update(compilations=len(item["compilations"]), ready_objects=len(ready),
                          new_objects_after_ready=sorted(after - ready))
    assert len(set(hashes.values())) == 2 and len(seeds) == 1 and set(prompt_hashes) == {8192, 13365}
    medians = {v: {key: statistics.median(rows[n][key] for n in cases[:4] if n.startswith(v))
                   for key in ("ready_after_start_s", "first_token_after_start_s", "request_ttft_s")}
               for v in ("stock", "patched")}
    key = "first_token_after_start_s"
    saved = medians["stock"][key] - medians["patched"][key]
    result = {"source_sha256": hashes, "prompt_sha256": prompt_hashes, "non_gdn_seed_files": list(seeds),
              "runs": rows, "low_cap_medians": medians, "first_token_seconds_saved": saved,
              "first_token_latency_reduction_pct": 100 * saved / medians["stock"][key]}
    (args.root / "cold-summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
