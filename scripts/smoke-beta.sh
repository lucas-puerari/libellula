#!/usr/bin/env bash
# No network, compiler or external model needed after packaging.
set -euo pipefail
cd "$(dirname "$0")/.."
host=$(rustc -vV | sed -n 's/^host: //p')
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
name="libellula-$version-$host"
cd target/dist
if command -v sha256sum >/dev/null; then
    sha256sum -c "$name.tar.gz.sha256"
else
    shasum -a 256 -c "$name.tar.gz.sha256"
fi
stage=$(mktemp -d "$PWD/smoke.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
tar -xzf "$name.tar.gz" -C "$stage"
cd "$stage/$name"
test -x scripts/fetch-qwen.sh
test -s THIRD_PARTY_NOTICES.txt
test "$(./libellula --version)" = "libellula $version"
./libellula inspect hardware
./libellula benchmark memory --memory 1MiB
