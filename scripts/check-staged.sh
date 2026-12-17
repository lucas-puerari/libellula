#!/bin/sh
# Reuse local build artifacts for a clean checkout. For a partial commit,
# test only the index without stashing or modifying the developer's files.
set -eu

if git diff --quiet && [ -z "$(git ls-files --others --exclude-standard)" ]; then
    exec make check
fi

snapshot=$(mktemp -d "${TMPDIR:-/tmp}/libellula-index.XXXXXXXX")
trap 'rm -rf "$snapshot"' EXIT
git checkout-index --all --prefix="$snapshot/"
make -C "$snapshot" check
