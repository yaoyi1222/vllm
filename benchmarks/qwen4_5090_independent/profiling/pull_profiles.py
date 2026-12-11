"""Copy closed profiler outputs; verify their hashes before releasing the GPU."""

import argparse
import hashlib
import json
import shlex
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath


REMOTE_LIST = """
import hashlib,json,sys
from pathlib import Path
root=Path('/workspace/independent/profiling') / sys.argv[2]
files=set(); completed=[]
for report,sub in [('full-requests.json','traces'),('proton-requests.json','proton')]:
    path=root/report
    if not path.exists():continue
    data=json.loads(path.read_text()); files.add(path)
    if data['complete']: completed.append(report)
    for group in data['groups']:
        files.update(root/sub/f for f in group['files'])
for meta in (root/'frontend-results').rglob('metadata.json'):
    files.update(p for p in meta.parent.iterdir() if p.is_file())
for name in ['stock-check.log','stock.sha256']:
    if (root/name).is_file():files.add(root/name)
if len(completed)==2:
    files.update(p for p in root.glob('*-server.log') if p.is_file())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as src:
        for buf in iter(lambda:src.read(4<<20),b''):h.update(buf)
    return h.hexdigest()
print(json.dumps({'completed':completed,'files':{str(p.relative_to(root)):
 [p.stat().st_size,p.stat().st_mtime_ns,digest(p) if sys.argv[1]=='hash' else None]
 for p in sorted(files)}}))
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ssh-config", required=True)
    parser.add_argument("--host", default="independent-5090")
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--variant", choices=("stock", "v2"), default="stock")
    args = parser.parse_args()
    ssh = ["ssh", "-F", args.ssh_config, "-o", "ControlMaster=auto", "-o",
           "ControlPersist=120", "-o", "ControlPath=/private/tmp/qwen-prof-%C"]
    args.dest.mkdir(parents=True, exist_ok=True)
    last = {}
    while True:
        command = [*ssh, args.host, "python3 - " + ("hash" if args.verify else "list")
                   + (" ." if args.variant == "stock" else " v2")]
        try:
            listing = json.loads(subprocess.check_output(command, input=REMOTE_LIST.encode()))
        except subprocess.CalledProcessError as exc:
            if args.follow and exc.returncode == 255:
                print("SSH interrupted; retrying the closed-file inventory", flush=True)
                time.sleep(8)
                continue
            raise
        files = listing["files"]
        if any(p.startswith("/") or ".." in PurePosixPath(p).parts or "\n" in p for p in files):
            raise ValueError("Invalid relative path in profiler export")
        changed = [p for p, meta in files.items() if last.get(p) != meta]
        if changed:
            with tempfile.NamedTemporaryFile("w") as pending:
                pending.write("\n".join(changed) + "\n")
                pending.flush()
                remote_dir = "/workspace/independent/profiling/"
                if args.variant == "v2":
                    remote_dir += "v2/"
                transfer = subprocess.run(["rsync", "-rt", "--files-from", pending.name,
                                           "-e", shlex.join(ssh), args.host + ":" + remote_dir,
                                           str(args.dest) + "/"])
                if transfer.returncode:
                    if args.follow:
                        print("Transfer interrupted; retrying closed files", flush=True)
                        time.sleep(8)
                        continue
                    transfer.check_returncode()
            print("Synchronized", len(files), "files", sum(v[0] for v in files.values()), "bytes", flush=True)
            last = dict(files)
        if args.verify:
            for p, (size, _, digest) in files.items():
                h = hashlib.sha256()
                with (args.dest / p).open("rb") as src:
                    for buf in iter(lambda: src.read(4 << 20), b""):
                        h.update(buf)
                if h.hexdigest() != digest or (args.dest / p).stat().st_size != size:
                    raise ValueError(f"Profiler export hash mismatch for {p}")
            (args.dest / "export-manifest.json").write_text(json.dumps(listing, indent=2) + "\n")
        if not args.follow or len(listing["completed"]) == (2 if args.variant == "stock" else 1):
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
