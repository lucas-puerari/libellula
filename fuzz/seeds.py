"""Write one small, well-formed seed input per fuzz target.

Usage: python3 -I fuzz/seeds.py fuzz/corpus

Each seed is a valid file of its format that the Qwen3 loader still
refuses (it lacks most tensors). It gives the fuzzer the magic numbers,
the header layout and the protobuf framing to mutate from.
"""

import json
import struct
import sys
from pathlib import Path


def gguf() -> bytes:
    def string(text: str) -> bytes:
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 2)
    meta = string("general.architecture") + struct.pack("<I", 8) + string("qwen3")
    meta += string("qwen3.block_count") + struct.pack("<II", 4, 1)
    # One F32 vector of 4 values at data offset 0.
    tensor = string("output_norm.weight") + struct.pack("<IQIQ", 1, 4, 0, 0)
    body = header + meta + tensor
    body += b"\0" * (-len(body) % 32)
    return body + struct.pack("<4f", 1, 2, 3, 4)


def safetensors() -> bytes:
    header = {
        "__metadata__": {"format": "pt"},
        "model.norm.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
    }
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + struct.pack("<4f", 1, 2, 3, 4)


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def field(number: int, data: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(data)) + data


def number(number: int, value: int) -> bytes:
    return varint(number << 3) + varint(value)


def onnx() -> bytes:
    node = field(1, b"x") + field(1, b"model.norm.weight") + field(2, b"y")
    node += field(3, b"norm") + field(4, b"SimplifiedLayerNormalization")
    node += field(5, field(1, b"epsilon") + bytes([0x15]) + struct.pack("<f", 1e-6))
    # TensorProto: dims, data type (1 is FLOAT), name and raw data.
    init = number(1, 4) + number(2, 1) + field(8, b"model.norm.weight")
    init += field(9, struct.pack("<4f", 1, 2, 3, 4))
    graph = field(1, node) + field(5, init)
    return number(1, 8) + field(7, graph)


def main() -> None:
    root = Path(sys.argv[1])
    for name, data in [("gguf", gguf()), ("safetensors", safetensors()), ("onnx", onnx())]:
        target = root / name
        target.mkdir(parents=True, exist_ok=True)
        (target / "seed").write_bytes(data)


if __name__ == "__main__":
    main()
