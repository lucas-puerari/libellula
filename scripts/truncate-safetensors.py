"""Keep the first layers of a sharded safetensors model.

Copies the embedding, the final norm, the output head and every tensor of
layers below LAYERS from the shards present in SOURCE into two shards in
TARGET, and sets num_hidden_layers in config.json. Only the shards holding
those tensors need to be downloaded. Libellula and the reference then run the
same truncated model, which checks the arithmetic of large models on a
small machine.

Usage: python3 -I scripts/truncate-safetensors.py SOURCE TARGET LAYERS
"""
import json
import re
import shutil
import struct
import sys
from pathlib import Path

LAYER = re.compile(r"model\.layers\.(\d+)\.")
CHUNK = 64 << 20


def layer_of(name):
    """The layer of a tensor, or None outside the layers."""
    match = LAYER.match(name)
    return None if match is None else int(match.group(1))


def header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        entries = json.loads(f.read(size))
    entries.pop("__metadata__", None)
    return 8 + size, entries


def write_shard(path, tensors):
    """tensors: list of (name, entry, source path, absolute source offset)."""
    out, offset = {}, 0
    for name, entry, _, _ in tensors:
        start, end = entry["data_offsets"]
        out[name] = {"dtype": entry["dtype"], "shape": entry["shape"],
                     "data_offsets": [offset, offset + end - start]}
        offset += end - start
    head = json.dumps(out).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as dst:
        dst.write(struct.pack("<Q", len(head)) + head)
        for _, entry, src, start in tensors:
            left = entry["data_offsets"][1] - entry["data_offsets"][0]
            with open(src, "rb") as f:
                f.seek(start)
                while left:
                    block = f.read(min(CHUNK, left))
                    if not block:
                        raise SystemExit(f"{src} is truncated")
                    dst.write(block)
                    left -= len(block)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    source, target, layers = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    index = json.loads((source / "model.safetensors.index.json").read_text())
    wanted = {}
    for name, shard in index["weight_map"].items():
        layer = layer_of(name)
        if layer is None or layer < layers:
            if Path(shard).name != shard:
                raise SystemExit(f"invalid shard name {shard!r}")
            wanted[name] = shard
    tensors = {}
    for shard in sorted(set(wanted.values())):
        path = source / shard
        if not path.is_file():
            raise SystemExit(f"missing {path}, which holds tensors to keep")
        base, entries = header(path)
        for name, entry in entries.items():
            if wanted.get(name) == shard:
                tensors[name] = (name, entry, path, base + entry["data_offsets"][0])
    if len(tensors) != len(wanted):
        raise SystemExit("the index lists tensors that its shards lack")
    target.mkdir(parents=True, exist_ok=True)
    layered = sorted((t for t in tensors if layer_of(t) is not None), key=lambda t: (layer_of(t), t))
    rest = sorted(t for t in tensors if layer_of(t) is None)
    shards = {"model-00001-of-00002.safetensors": layered,
              "model-00002-of-00002.safetensors": rest}
    weight_map = {}
    for shard, names in shards.items():
        write_shard(target / shard, [tensors[n] for n in names])
        weight_map.update({n: shard for n in names})
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
    config = json.loads((source / "config.json").read_text())
    config["num_hidden_layers"] = layers
    if isinstance(config.get("layer_types"), list):
        config["layer_types"] = config["layer_types"][:layers]
    (target / "config.json").write_text(json.dumps(config, indent=2))
    for extra in ("tokenizer.json", "tokenizer_config.json"):
        if (source / extra).is_file():
            shutil.copy(source / extra, target / extra)


if __name__ == "__main__":
    main()
