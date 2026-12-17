"""Check that an ONNX QMoE export holds the routers and experts of the
Hugging Face model it was exported from. ONNX Runtime and Libellula agree on
what the export computes; this checks that the export is the model: each
quantized weight the nearest code to the original, so no expert, gate or
up row or router row is misplaced.

Usage: check-onnx-moe-export.py ONNX_DIR HF_DIR
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx

# Rounding to the nearest code is off by at most half a step.
HALF = 0.5 + 1e-3


class Safetensors:
    """Tensors of a sharded Hugging Face checkpoint, read as F32."""

    def __init__(self, directory: Path) -> None:
        index = directory / "model.safetensors.index.json"
        if index.exists():
            files = set(json.loads(index.read_text())["weight_map"].values())
        else:
            files = {"model.safetensors"}
        self.tensors = {}
        for name in sorted(files):
            path = directory / name
            with path.open("rb") as file:
                (size,) = struct.unpack("<Q", file.read(8))
                header = json.loads(file.read(size))
            for key, info in header.items():
                if key != "__metadata__":
                    self.tensors[key] = (path, 8 + size, info)

    def get(self, name: str) -> np.ndarray:
        path, base, info = self.tensors[name]
        start, end = info["data_offsets"]
        raw = np.fromfile(path, np.uint8, end - start, offset=base + start)
        if info["dtype"] == "BF16":
            values = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] in ("F16", "F32"):
            values = raw.view(np.float16 if info["dtype"] == "F16" else np.float32)
        else:
            raise SystemExit(f"unsupported {info['dtype']} tensor {name}")
        return values.astype(np.float32).reshape(info["shape"])


class Export:
    """Nodes and initializers of an ONNX model with external data."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        model = onnx.load(directory / "model.onnx", load_external_data=False)
        self.nodes = {node.name: node for node in model.graph.node}
        self.inits = {init.name: init for init in model.graph.initializer}

    def get(self, name: str) -> np.ndarray:
        init = self.inits[name]
        dtype = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        shape = list(init.dims)
        if init.raw_data:
            return np.frombuffer(init.raw_data, dtype).reshape(shape)
        entries = {entry.key: entry.value for entry in init.external_data}
        path = self.directory / entries["location"]
        count = int(np.prod(shape))
        offset = int(entries.get("offset", 0))
        return np.fromfile(path, dtype, count, offset=offset).reshape(shape)


def unpack(codes: np.ndarray, scales: np.ndarray, cols: int, bits: int):
    """Codes centered on the middle code, and the signed scale of each."""
    if bits == 4:
        low, high = codes & 0x0F, codes >> 4
        codes = np.stack([low, high], axis=-1).reshape(*codes.shape[:-1], -1)
    codes = codes[..., :cols].astype(np.float32) - (1 << (bits - 1))
    scales = np.repeat(scales.astype(np.float32), cols // scales.shape[-1], axis=-1)
    return codes, scales


def compare(name: str, codes, scales, expected, bits: int, worst: dict) -> None:
    """Each code must be the original rounded to the nearest code, the
    range clipped: the builder maps a block's largest magnitude to the
    lowest code, so the other end can exceed the highest."""
    middle = 1 << (bits - 1)
    zero = scales == 0
    exact = np.clip(expected / np.where(zero, 1, scales), -middle, middle - 1)
    within = np.where(zero, expected == 0, np.abs(codes - exact) <= HALF)
    if not within.all():
        raise SystemExit(f"{name}: {int((~within).sum())} weights are not their nearest code")
    actual = codes * scales
    relative = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30)
    worst["relative"] = max(worst["relative"], float(relative))


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    export, model = Export(Path(sys.argv[1])), Safetensors(Path(sys.argv[2]))
    config = json.loads((Path(sys.argv[2]) / "config.json").read_text())
    layers, experts = config["num_hidden_layers"], config["num_experts"]
    hidden, dim = config["moe_intermediate_size"], config["hidden_size"]
    worst = {"relative": 0.0}
    for layer in range(layers):
        prefix = f"model.layers.{layer}.mlp"
        router = next(
            node
            for name, node in export.nodes.items()
            if name.startswith(f"/model/layers.{layer}/moe/router/") and node.op_type == "MatMulNBits"
        )
        bits = next(a.i for a in router.attribute if a.name == "bits")
        codes = export.get(router.input[1]).reshape(experts, -1)
        codes, scales = unpack(codes, export.get(router.input[2]), dim, bits)
        router = model.get(f"{prefix}.gate.weight")
        compare(f"layer {layer} router", codes, scales, router, bits, worst)
        qmoe = export.nodes[f"/model/layers.{layer}/moe/QMoE"]
        bits = next(a.i for a in qmoe.attribute if a.name == "expert_weight_bits")
        fc1 = export.get(qmoe.input[2]), export.get(qmoe.input[3])
        fc2 = export.get(qmoe.input[5]), export.get(qmoe.input[6])
        for expert in range(experts):

            def weight(part: str, expert: int = expert) -> np.ndarray:
                return model.get(f"{prefix}.experts.{expert}.{part}_proj.weight")

            codes, scales = unpack(fc1[0][expert], fc1[1][expert], dim, bits)
            # Gate and up rows alternate.
            for part, first in (("gate", 0), ("up", 1)):
                rows = slice(first, 2 * hidden, 2)
                name = f"layer {layer} expert {expert} {part}"
                compare(name, codes[rows], scales[rows], weight(part), bits, worst)
            codes, scales = unpack(fc2[0][expert], fc2[1][expert], hidden, bits)
            name = f"layer {layer} expert {expert} down"
            compare(name, codes, scales, weight("down"), bits, worst)
    print(
        f"{layers} layers, {experts} experts: every weight is its nearest code, "
        f"largest relative error {worst['relative']:.4f}"
    )


if __name__ == "__main__":
    main()
