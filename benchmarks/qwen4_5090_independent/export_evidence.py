"""Pack measurement outputs on the instance, then verify every file locally."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath


PATTERNS = (
    "results/*.json", "results/*.log", "results/*.csv", "results/*-sha256.txt",
    "attention/results/*.json", "attention/results/*.log", "attention/results/*.txt",
    "attention/results/*.csv", "attention/results/*.tgz",
    "hyper/final-bench.*", "hyper/layer-pytest.log", "hyper/full-layer*",
    "request-path/cpu-*.json", "request-path/stream-*.json", "request-path/verify-*.json",
    "warmup/stock-*/measure.json", "warmup/stock-*/server.log",
    "warmup/patched-*/measure.json", "warmup/patched-*/server.log",
    "results/quality-repeats/*/trial-*.json",
    "profiling/hotspots/hc-down-probe.json", "profiling/hotspots/hc-down-probe.log",
    "profiling/hotspots/ba-*.json", "profiling/hotspots/ba-status", "profiling/hotspots/ba-*.log",
)


def pack(root, dest):
    files = sorted({p for pattern in PATTERNS for p in root.glob(pattern)
                    if p.is_file() and not p.is_symlink()})
    manifest = {}
    with tarfile.open(dest, "w:gz") as archive:
        for p in files:
            relative = p.relative_to(root).as_posix()
            blob = p.read_bytes()
            manifest[relative] = hashlib.sha256(blob).hexdigest()
            item = tarfile.TarInfo(relative)
            item.size = len(blob)
            archive.addfile(item, io.BytesIO(blob))
        report = (json.dumps(manifest, indent=2) + "\n").encode()
        item = tarfile.TarInfo("export-manifest.json")
        item.size = len(report)
        archive.addfile(item, io.BytesIO(report))
    print(len(files), hashlib.sha256(dest.read_bytes()).hexdigest())


def verify(root, src, expected):
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Downloaded archive SHA-256 differs from the instance")
    with tarfile.open(src, "r:gz") as archive:
        raw = archive.extractfile("export-manifest.json").read()
        manifest = json.loads(raw)
        if set(archive.getnames()) != {*manifest, "export-manifest.json"}:
            raise ValueError("Archive contents do not match its manifest")
        for relative, target_hash in manifest.items():
            name = PurePosixPath(relative)
            if name.is_absolute() or ".." in name.parts or not any(
                name.match(pattern) for pattern in PATTERNS
            ):
                raise ValueError("Unexpected path in the results archive")
            blob = archive.extractfile(relative).read()
            if hashlib.sha256(blob).hexdigest() != target_hash:
                raise ValueError(f"Checksum mismatch for {relative}")
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".export-partial")
            tmp.write_bytes(blob)
            tmp.replace(target)
    (root / "results/export-manifest.json").write_bytes(raw)
    print(f"Verified {len(manifest)} files and outer SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("pack", "verify"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.operation == "pack":
        pack(args.root, args.archive)
    else:
        verify(args.root, args.archive, args.sha256)


if __name__ == "__main__":
    main()
