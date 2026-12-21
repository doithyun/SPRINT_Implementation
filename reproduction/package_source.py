"""Create a private Colab input bundle from the pinned official checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

HEAD = "44ea9720df0784ca3b1c2a901a2767835a57e039"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path, help="Path to the official Git checkout")
parser.add_argument("--output", type=Path, default=Path("reproduction_upload.zip"))
args = parser.parse_args()
upstream = args.upstream.resolve()
helpers = Path(__file__).resolve().parent


def git(*parts):
    return subprocess.check_output(["git", "-C", str(upstream), *parts])


if git("rev-parse", "HEAD").decode().strip() != HEAD:
    raise SystemExit(f"Check out upstream commit {HEAD} first.")

names = git("ls-tree", "-r", "--name-only", HEAD).decode().splitlines()
files = {}
for name in names:
    if name.endswith(".py") or name in {
        "README.md", "env.yml", "run.sh", "dataset.tar.gz", "uncertainty.tar.gz"
    }:
        files[name] = git("show", f"{HEAD}:{name}")
for name in ("preflight.py", "run_stage.py", "compare.py", "colab_process.py"):
    files[f"reproduction/{name}"] = (helpers / name).read_bytes()

manifest = {"git_head": HEAD, "sha256": {
    name: hashlib.sha256(data).hexdigest() for name, data in files.items()
}}
with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
    for name, data in files.items():
        bundle.writestr(name, data)
    bundle.writestr("reproduction/source_manifest.json", json.dumps(manifest, indent=2))
print(f"Created {args.output.resolve()}")
