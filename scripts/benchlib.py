"""Helpers shared by the multi-engine benchmark scripts."""

import csv
import hashlib
import struct
import subprocess

# Repeated to make the long prompts that measure prefill.
LONG = ("The history of satellite operations began with simple telemetry links that "
        "reported temperature, voltage and attitude to a single ground station. "
        "Operators compared each value with its limits and decided by hand when to "
        "fire thrusters or switch a transmitter to a backup unit. As fleets grew, "
        "the work moved to software that watches every channel, predicts passes, "
        "plans contacts and flags anomalies before they become failures. ")


def sha256(path):
    """Hex SHA-256 of a file, read in 1 MiB pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command):
    """Run one engine and return its single CSV row with common timing keys."""
    process = subprocess.run(list(map(str, command)), capture_output=True)
    if process.returncode:
        raise SystemExit(f"{command[0]} failed ({process.returncode})\n"
                         f"{process.stderr[-2000:].decode(errors='replace')}")
    row, = csv.DictReader(process.stdout.decode().splitlines())
    if "ttft_ns" in row:
        row["ttft_s"] = int(row["ttft_ns"]) / 1e9
        row["through_last_id_s"] = (int(row["ttft_ns"]) + int(row["decode_ns"])) / 1e9
        row["peak_rss_bytes"] = row["process_peak_rss_bytes"]
    return row


def prefix(a, b):
    """Length of the common prefix of two sequences."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def gguf_string(path, key):
    """A string metadata value from a GGUF v2 or v3 file, or None if absent."""
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def unpack(fmt):
            size = struct.calcsize(fmt)
            data = f.read(size)
            if len(data) != size:
                raise SystemExit(f"{path}: truncated GGUF metadata")
            return struct.unpack(fmt, data)[0]

        def text():
            return f.read(unpack("<Q"))

        if f.read(4) != b"GGUF" or unpack("<I") not in (2, 3):
            raise SystemExit(f"{path}: not a GGUF v2 or v3 file")
        unpack("<Q")
        for _ in range(unpack("<Q")):
            name, kind = text().decode(), unpack("<I")
            if kind == 8:
                value = text()
                if name == key:
                    return value.decode()
            elif kind == 9:
                item, count = unpack("<I"), unpack("<Q")
                if item == 8:
                    for _ in range(count):
                        text()
                elif item in scalar:
                    f.seek(scalar[item] * count, 1)
                else:
                    raise SystemExit(f"{path}: unsupported nested GGUF array in {name}")
            elif kind in scalar:
                f.seek(scalar[kind], 1)
            else:
                raise SystemExit(f"{path}: unknown GGUF metadata type {kind} in {name}")
    return None
