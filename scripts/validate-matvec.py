"""Offline cross-check of a local matrix or small generated packed fixtures."""

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import subprocess
import tempfile


def mlx_matrix(folder, name):
    """Read the layout of a single-file affine MLX layer."""
    config = json.loads((folder / "config.json").read_text())["quantization"]
    config.update(config.get(name, {}))
    group = config["group_size"]
    if config["bits"] != 4 or config["mode"] != "affine" or group not in (32, 64, 128):
        raise ValueError("Expected affine 4-bit MLX with groups of 32, 64 or 128")
    path = folder / "model.safetensors"
    with path.open("rb") as src:
        size, = struct.unpack("<Q", src.read(8))
        if size > 16 * 1024**2:
            raise ValueError("Unexpected safetensors header size")
        index = json.loads(src.read(size))
    rows, words = index[f"{name}.weight"]["shape"]
    cols = words * 8
    if not rows or not cols or cols % group:
        raise ValueError("Invalid group alignment")
    offsets = []
    for suffix, dtype, width, stride in [
        ("weight", "U32", words, 4),
        ("scales", "BF16", cols // group, 2),
        ("biases", "BF16", cols // group, 2),
    ]:
        desc = index[f"{name}.{suffix}"]
        start, end = desc["data_offsets"]
        if (desc["dtype"] != dtype or desc["shape"] != [rows, width]
                or start < 0 or end - start != rows * width * stride
                or end + size + 8 > path.stat().st_size):
            raise ValueError(f"Unexpected {suffix} layout")
        offsets.append(8 + size + start)
    return path, "affine4", rows, cols, group, offsets


def gguf_matrix(path, name):
    """Get the validated range from the same public CLI used for inspection."""
    report = subprocess.check_output(
        ["cargo", "run", "--release", "--locked", "--quiet", "--bin", "libellula",
         "--", "inspect", str(path)], text=True,
    )
    for line in report.splitlines()[4:]:
        offset, _, dtype, shape, label = line.split("\t")
        if label == json.dumps(name, ensure_ascii=False):
            if dtype not in ("Q4_0", "Q4_K"):
                raise ValueError(f"Unsupported validation type {dtype}")
            cols, rows = json.loads(shape)
            return path, dtype, rows, cols, 0, [int(offset)]
    raise ValueError(f"Tensor not found: {name}")


def bf16(stream):
    return struct.unpack("<f", b"\0\0" + stream.read(2))[0]


def affine_terms(streams, x, group):
    weights, scales, biases = streams
    for start in range(0, len(x), group):
        bits = int.from_bytes(weights.read(group // 2), "little")
        inputs = x[start:start + group]
        dot = sum(((bits >> (4 * j)) & 15) * v for j, v in enumerate(inputs))
        yield bf16(scales) * dot + bf16(biases) * sum(inputs)


def ggml_terms(stream, x, dtype):
    # Reference contracts the integer codes before applying the group factors.
    if dtype == "Q4_0":
        for start in range(0, len(x), 32):
            scale, = struct.unpack("<e", stream.read(2))
            packed = stream.read(16)
            codes = [b % 16 for b in packed] + [b // 16 for b in packed]
            yield scale * sum((q - 8) * v for q, v in zip(codes, x[start:start+32]))
        return
    for start in range(0, len(x), 256):
        d, m = struct.unpack("<ee", stream.read(4))
        factors = stream.read(12)
        sc = [b % 64 for b in factors[:4]]
        mn = [b % 64 for b in factors[4:8]]
        sc.extend((a // 64) * 16 + c % 16 for a, c in zip(factors[:4], factors[8:]))
        mn.extend((a // 64) * 16 + c // 16 for a, c in zip(factors[4:8], factors[8:]))
        for pair in range(4):
            packed = stream.read(32)
            for half in range(2):
                g = pair * 2 + half
                i = start + 32 * g
                inputs = x[i:i+32]
                dot = sum((b // (16 ** half) % 16) * v for b, v in zip(packed, inputs))
                yield d * sc[g] * dot - m * mn[g] * sum(inputs)


def validate(tensor, layout_info):
    path, dtype, rows, cols, group, offsets = layout_info
    print(f"{tensor}: {rows} x {cols}, {dtype}", flush=True)
    # Round generated inputs to the same f32 values the kernel receives.
    seed = os.environ.get("SEED")
    if seed:
        rng = random.Random(int(seed))
        values = [rng.uniform(-1, 1) for _ in range(cols)]
    else:
        values = [(i * 13 % 17) - 8 for i in range(cols)]
    data = struct.pack(f"<{cols}f", *values)
    x = struct.unpack(f"<{cols}f", data)
    with tempfile.TemporaryDirectory(prefix="libellula-matvec-") as directory:
        vector = Path(directory) / "input.bin"
        vector.write_bytes(data)
        reference = Path(directory) / "reference.bin"
        with ExitStack() as stack, reference.open("wb") as out:
            streams = [stack.enter_context(path.open("rb")) for _ in offsets]
            for stream, offset in zip(streams, offsets):
                stream.seek(offset)
            for _ in range(rows):
                terms = (affine_terms(streams, x, group) if dtype == "affine4"
                         else ggml_terms(streams[0], x, dtype))
                out.write(struct.pack("<d", math.fsum(terms)))
        layout = " ".join(map(str, [dtype, rows, cols, group, *offsets]))
        subprocess.run(
            ["cargo", "test", "--release", "--locked", "-p", "libellula-cpu",
             "--test", "local", "--", "--ignored", "--nocapture"],
            env={**os.environ, "LIBELLULA_MODEL": str(path), "LIBELLULA_LAYOUT": layout,
                 "LIBELLULA_INPUT": str(vector), "LIBELLULA_REFERENCE": str(reference)}, check=True,
        )


def synthetic():
    # Odd row count and nonzero offsets exercise short final blocks and
    # address calculations. The same F64 oracle handles local tensors.
    rows, cols = 137, 1024
    rng = random.Random(42)
    with tempfile.TemporaryDirectory(prefix="libellula-packed-") as directory:
        path = Path(directory) / "weights.bin"
        for dtype, group in [("Q4_0", 0), ("Q4_K", 0), ("affine4", 32),
                             ("affine4", 64), ("affine4", 128)]:
            with path.open("wb") as file:
                file.write(b"fixture")
                offsets = [file.tell()]
                if group:
                    file.write(rng.randbytes(rows * cols // 2))
                    for factor in [1 / 256, -1 / 32]:
                        offsets.append(file.tell())
                        for _ in range(rows * cols // group):
                            file.write(struct.pack("<f", rng.randint(1, 8) * factor)[2:])
                elif dtype == "Q4_0":
                    for _ in range(rows * cols // 32):
                        file.write(struct.pack("<e", rng.uniform(-0.02, 0.02)))
                        file.write(rng.randbytes(16))
                else:
                    for _ in range(rows * cols // 256):
                        file.write(struct.pack("<ee", 1 / 4096, 1 / 512))
                        file.write(rng.randbytes(140))
            validate(f"synthetic {dtype} group {group}", (path, dtype, rows, cols, group, offsets))


if __name__ == "__main__":
    if sys.argv[1:] == ["--synthetic"]:
        synthetic()
    else:
        model = Path(os.environ["MODEL"]).expanduser()
        tensor = os.environ["TENSOR"]
        resolve = mlx_matrix if model.is_dir() else gguf_matrix
        validate(tensor, resolve(model, tensor))
