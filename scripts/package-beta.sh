#!/usr/bin/env bash
# Build for this Rust host. Only explicitly listed release inputs are packed.
set -euo pipefail
cd "$(dirname "$0")/.."
host=$(rustc -vV | sed -n 's/^host: //p')
cargo build --locked --release --bin libellula --target "$host"

"${PYTHON:-python3}" - "$host" <<'PY'
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

host = sys.argv[1]
metadata = json.loads(subprocess.check_output([
    "cargo", "metadata", "--locked", "--offline", "--format-version", "1",
    "--filter-platform", host,
]))
packages = metadata["packages"]
cli = next(p for p in packages if p["name"] == "libellula-cli")
name = f"libellula-{cli['version']}-{host}"
exe = "libellula.exe" if "windows" in host else "libellula"
binary = Path(metadata["target_directory"]) / host / "release" / exe
dist = Path("target/dist")
dist.mkdir(parents=True, exist_ok=True)
epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))

files = {exe: binary, "README.md": Path("README.md"), "CHANGELOG.md": Path("CHANGELOG.md"),
         "scripts/fetch-qwen.sh": Path("scripts/fetch-qwen.sh")}
for script in ["benchmark-beta.py", "benchmark-datapoint.py", "benchlib.py", "colibri-cpu.py",
               "llama-cpu.cpp"]:
    path = Path("scripts") / script
    files[path.as_posix()] = path
for path in Path("docs").rglob("*"):
    if path.suffix in {".md", ".csv"}:
        files[path.as_posix()] = path
for path in [*Path(".").glob("LICENSE*"), *Path(".").glob("NOTICE*")]:
    if path.is_file():
        files[path.name] = path

# Preserve license texts for all locked third-party crates on this platform,
# including build dependencies. Keep local registry paths out of the bundle.
notices = ["Third-party Cargo dependencies (including build dependencies)", ""]
for package in sorted(packages, key=lambda p: p["id"]):
    if package["id"] in metadata["workspace_members"]:
        continue
    crate = f"{package['name']}-{package['version']}"
    notices.append(f"{crate}  {package['license'] or 'see bundled license'}")
    for path in Path(package["manifest_path"]).parent.iterdir():
        if path.is_file() and path.name.upper().startswith(("LICENSE", "UNLICENSE", "COPYING", "NOTICE")):
            files[f"licenses/{crate}/{path.name}"] = path

with tempfile.TemporaryDirectory(dir=dist) as staging:
    staging = Path(staging)
    notice = staging / "THIRD_PARTY_NOTICES.txt"
    notice.write_text("\n".join(notices) + "\n", encoding="utf-8")
    files[notice.name] = notice
    archive = staging / f"{name}.tar.gz"
    # Normalize gzip and tar metadata so identical inputs yield identical bytes.
    with archive.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=epoch) as gz:
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for entry, path in sorted(files.items()):
                if path.is_symlink() or not path.is_file():
                    sys.exit(f"Expected a regular release input at {path}")
                info = tarfile.TarInfo(f"{name}/{entry}")
                info.size = path.stat().st_size
                info.mode = 0o755 if entry in (exe, "scripts/fetch-qwen.sh") else 0o644
                info.mtime = epoch
                with path.open("rb") as source:
                    tar.addfile(info, source)
    checksum = staging / f"{archive.name}.sha256"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    for path in (archive, checksum):
        print(path.replace(dist / path.name))
PY
