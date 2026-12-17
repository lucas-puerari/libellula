#!/usr/bin/env bash
# Export a Hugging Face safetensors directory with the pinned ONNX Runtime
# GenAI builder, for CPU, and add the config.json Libellula reads. Qwen3 MoE,
# which the builder lacks, goes through scripts/export-onnx-qwen3moe.py.
#
# Usage: export-onnx.sh HF_DIR OUT_DIR int4|int8 BLOCK_SIZE SHA256
# SHA256 is that of the exported model.onnx.data: the builder is
# deterministic, so a different hash means a different builder or source.
# PYTHON names an interpreter with scripts/onnx-builder-requirements.txt
# installed (default python3). An existing OUT_DIR is left as it is.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -ne 5 ]; then
    sed -n '2,10p' "$0" >&2
    exit 2
fi
hf=$1 out=$2 precision=$3 block=$4 expected=$5
python=${PYTHON:-python3}
if [ -e "$out/model.onnx" ]; then
    echo "$out already exported"
    exit 0
fi
for file in config.json tokenizer.json; do
    [ -f "$hf/$file" ] || { echo "missing $hf/$file: fetch the safetensors model first" >&2; exit 1; }
done
# Refuse other builder versions: the references hold for these only.
"$python" -I - scripts/onnx-builder-requirements.txt <<'PY'
import importlib.metadata
import sys

wrong = []
for line in open(sys.argv[1]):
    line = line.strip()
    if line and not line.startswith("#"):
        name, version = line.split("==")
        try:
            found = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found = "missing"
        if found != version:
            wrong.append(f"{name} {found} (need {version})")
if wrong:
    sys.exit("install scripts/onnx-builder-requirements.txt: " + ", ".join(wrong))
PY
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
if grep -q '"model_type": *"qwen3_moe"' "$hf/config.json"; then
    "$python" -I scripts/export-onnx-qwen3moe.py "$hf" "$work/out" "$precision" "$block"
else
    "$python" -I -m onnxruntime_genai.models.builder -i "$hf" -o "$work/out" -p "$precision" -e cpu \
        -c "$work/cache" --extra_options "block_size=$block"
fi
if command -v sha256sum >/dev/null; then
    hash=(sha256sum)
else
    hash=(shasum -a 256)
fi
actual=$("${hash[@]}" "$work/out/model.onnx.data" | cut -d' ' -f1)
if [ "$actual" != "$expected" ]; then
    echo "model.onnx.data has SHA-256 $actual, expected $expected" >&2
    exit 1
fi
cp "$hf/config.json" "$work/out/"
mkdir -p "$(dirname "$out")"
mv "$work/out" "$out"
echo "exported $out"
