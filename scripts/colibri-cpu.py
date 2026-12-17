"""Measure one unmodified Colibri 2.4 qwen36 process on CPU (macOS/Linux).

First run .local/bin/coli import MODEL.gguf --mode link --out target/colibri-beta/qwen
Then pass the same pipe-separated prompt_ids printed by llama-cpu, for example
python3 scripts/colibri-cpu.py target/colibri-beta/qwen '785|6722|315|9625|374' 8 20

The JSON reference mode takes exact IDs, adds no template and generates a fixed
number of greedy tokens, even past EOS. Its TTFT is prefill through first argmax
(1 ms resolution). Its Speed includes prefill (0.01 token/s resolution).
through_last_id_s times process launch through the post-generation TTFT report,
including startup and output formatting. ttft_s estimates launch through first
argmax by subtracting decode from that interval. Peak RSS covers the whole child.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

CONTEXT = 4096


def measure(args, prompt, reference):
    # The reference suffix determines the length and is compared only *after*
    # generation. No teacher forcing, draft lookup, inherited overrides or GPU.
    reference.write_text(json.dumps({
        "prompt_ids": prompt,
        "full_ids": prompt + [0] * args.limit,
    }), encoding="utf-8")
    env = {
        "SNAP": str(args.model.resolve()),
        "OMP_NUM_THREADS": str(args.threads),
        "Q36_MAXT": str(CONTEXT),
        "Q36_KV": "f32",
        "COLI_LOOKUP": "0",
    }
    # The first positional parameter is the MoE expert-cache cap per layer;
    # `coli` derives it from --ram. RAM_GB alone does not size the cache.
    command = [args.engine.resolve(), str(args.cap), "4", reference]
    with tempfile.TemporaryFile(dir=reference.parent) as output:
        elapsed = None
        start = time.perf_counter()
        with subprocess.Popen(command, stdout=output, stderr=subprocess.PIPE, env=env) as child:
            log = []
            for line in child.stderr:
                if line.startswith(b"TTFT: "):
                    elapsed = time.perf_counter() - start
                log.append(line)
        output.seek(0)
        data = output.read()
    stderr = b"".join(log)
    raw = re.search(rb"^C engine : ([0-9 ]+)$", data, re.M)
    first = re.search(rb"^TTFT: ([0-9.]+) s ", stderr, re.M)
    speed = re.search(rb"^Speed: ([0-9.]+) tok/s ", stderr, re.M)
    if elapsed is None or not (raw and first and speed):
        raise SystemExit(stderr.decode(errors="replace") or "Missing Colibri output")
    ids = list(map(int, raw[1].split()))
    # qwen36 deliberately returns 1 for a mismatch with the zero suffix.
    matches = ids.count(0)
    expected = f"Matching tokens: {matches}/{args.limit}".encode()
    if (len(ids) != args.limit or expected not in data.splitlines()
            or child.returncode != int(matches != args.limit)):
        raise SystemExit(f"Unexpected reference result (exit {child.returncode}): {data!r}")
    prefill = float(first[1])
    rate = float(speed[1])
    if rate <= 0:
        raise SystemExit('Colibri speed below reporting precision')
    total = len(ids) / rate
    decode = total - prefill if len(ids) > 1 else 0
    if prefill <= 0 or (len(ids) > 1 and decode <= 0) or elapsed <= decode:
        raise SystemExit("Colibri timing below reporting precision")
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {
        "threads": args.threads,
        "prompt_ids": "|".join(map(str, prompt)),
        "ids": "|".join(map(str, ids)),
        "ttft_s": elapsed - decode,
        "prefill_tokens_s": len(prompt) / prefill,
        "decode_tokens_s": (len(ids) - 1) / decode if decode else 0,
        "through_last_id_s": elapsed,
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory created with coli import --mode link")
    parser.add_argument("prompt_ids", help="pipe-separated token IDs")
    parser.add_argument("threads", type=int)
    parser.add_argument("limit", type=int)
    parser.add_argument("--engine", type=Path, default=Path(".local/libexec/colibri/qwen36"))
    parser.add_argument("--cap", type=int,
                        help="MoE expert-cache slots per layer, required for MoE models: "
                        "about 52 for 8 GiB on Qwen3-30B-A3B (dense models ignore it)")
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or not 1 <= args.limit <= CONTEXT:
        parser.error(f"expected 1–64 threads and 1–{CONTEXT} generated IDs")
    metadata = json.loads((args.model / "gguf.json").read_text(encoding="utf-8"))
    if metadata["mode"] != "link" or metadata["arch"] not in ("qwen3", "qwen3moe"):
        parser.error("expected a linked Qwen3 or Qwen3-MoE GGUF")
    # With one slot per layer every MoE expert comes from disk, which is not
    # a fair comparison point. Dense models keep all MLP weights resident.
    if metadata["arch"] == "qwen3moe" and args.cap is None:
        parser.error("Qwen3-MoE needs --cap, the expert-cache slots per layer")
    args.cap = args.cap or 1
    vocab = json.loads((args.model / "config.json").read_text(encoding="utf-8"))["vocab_size"]
    try:
        prompt = list(map(int, args.prompt_ids.split("|")))
    except ValueError:
        parser.error("expected pipe-separated integers")
    if len(prompt) + args.limit > CONTEXT or any(i < 0 or i >= vocab for i in prompt):
        parser.error(f"context over {CONTEXT} tokens or token ID outside vocabulary")
    with tempfile.TemporaryDirectory(dir=args.model.parent) as directory:
        row = measure(args, prompt, Path(directory) / "prompt.json")
    writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)


if __name__ == "__main__":
    main()
