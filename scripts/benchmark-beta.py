"""Measure greedy CPU decode from fresh processes, retaining divergent outputs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys
import tempfile

from benchlib import LONG, prefix, run, sha256

GOLD = "The chemical symbol for gold is"
# The last workload is a prompt of about 600 tokens, to measure prefill.
QWEN = [(GOLD, 8), ("1, 2, 3,", 8), ("La capitale italiana è", 8), (GOLD, 32), (LONG * 8, 16)]
MINISTRAL = [(GOLD, 20), (GOLD, 32)]


def measure(args, prompt, limit, digest):
    threads = str(args.threads)
    # `default` keeps llama.cpp's weight repacking and automatic flash attention.
    llama = [args.llama, args.model, prompt, threads, str(limit), "default"]
    # Obtain exact input IDs for the Colibri reference runner before timing.
    inputs = run(llama)["prompt_ids"]
    small = args.suite == "qwen"
    memory, cache = ("1GiB", "512MiB") if small else ("2304MiB", "2112MiB")

    def libellula(exe, budget, pinned):
        return [exe, "benchmark", "inference", args.model, "--prompt", prompt, "--threads",
                threads, "--max-tokens", str(limit), "--memory", budget, "--cache", pinned,
                "--prefill-batch", "512", "--q8", "--csv"]

    commands = {"libellula": libellula(args.libellula, memory, cache), "llama.cpp": llama}
    if small:
        commands["colibri"] = [sys.executable, Path(__file__).with_name("colibri-cpu.py"),
                               args.colibri, inputs, threads, str(limit), "--engine", args.engine]
    else:
        if args.baseline:
            commands["baseline"] = libellula(args.baseline, memory, cache)
        if limit == 20:
            commands["stream"] = libellula(args.libellula, "256MiB", "192MiB")

    samples = []
    previous = {}
    names = list(commands)
    for rep in range(args.runs):
        group = {}
        for name in names:
            row = run(commands[name])
            if row["threads"] != threads or row["prompt_ids"] != inputs:
                raise SystemExit(f"Input mismatch in {name}: {row}")
            ids = list(map(int, row["ids"].split("|")))
            if len(ids) != limit:
                raise SystemExit(f"Early stop in {name}: {len(ids)}/{limit} tokens")
            if previous.setdefault(name, ids) != ids:
                raise SystemExit(f"Unstable output from {name} on {prompt!r}")
            fields = ("ttft_s", "prefill_tokens_s", "decode_tokens_s",
                      "through_last_id_s", "peak_rss_bytes")
            for key in fields:
                if not math.isfinite(float(row[key])) or float(row[key]) <= 0:
                    raise SystemExit(f"Invalid {key} in {name}")
            sample = dict(model=args.model.name, sha256=digest, prompt=prompt, limit=limit,
                          run=rep + 1, order=len(group) + 1, engine=name, threads=threads,
                          prompt_ids=inputs, ids=row["ids"])
            sample.update({k: row[k] for k in fields})
            for k in ("memory_bytes", "cache_bytes", "bytes_read", "cache_hits", "cache_misses"):
                sample[k] = row.get(k, "")
            group[name] = sample
        for name, sample in group.items():
            for key, ref in [("prefix_llama", "llama.cpp"), ("prefix_libellula", "libellula")]:
                sample[key] = prefix(previous[name], previous[ref])
            samples.append(sample)
        names = names[1:] + names[:1]
    if "baseline" in previous and previous["baseline"] != previous["libellula"]:
        raise SystemExit("Libellula output changed from the baseline")
    if "stream" in previous and previous["stream"] != previous["libellula"]:
        raise SystemExit("Libellula output changed with the weight budget")
    for name in commands:
        subset = [s for s in samples if s["engine"] == name]
        stats = [median(float(s[k]) for s in subset) for k in fields]
        ttft, pre, dec, elapsed, rss = stats
        print(f"{prompt[:24]!r} {len(inputs.split('|'))} in {limit} out {name:10}  {ttft*1000:.1f} ms  {pre:.2f} pp  "
              f"{dec:.2f} tg  {elapsed:.3f} s  {rss/2**20:.1f} MiB  "
              f"prefix vs llama {subset[0]['prefix_llama']}/{limit}", flush=True)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--suite", choices=["qwen", "ministral"], default="qwen")
    parser.add_argument("--libellula", type=Path, default=Path("target/release/libellula"))
    parser.add_argument("--baseline", type=Path, help="optional previous Ministral Q8 binary")
    parser.add_argument("--llama", type=Path, default=Path("target/llama-upstream"))
    parser.add_argument("--colibri", type=Path, default=Path("target/colibri-beta/qwen"))
    parser.add_argument("--engine", type=Path, default=Path(".local/libexec/colibri/qwen36"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or not 1 <= args.threads <= 64:
        parser.error("Expected positive repetitions and 1–64 threads")
    if args.suite == "qwen":
        meta = json.loads((args.colibri / "gguf.json").read_text())
        if not args.model.samefile(meta["gguf"]):
            parser.error("Colibri must link the exact same GGUF")
        if args.baseline:
            parser.error("--baseline is only supported with --suite ministral")
    out = args.output or Path(f"target/benchmarks/beta-{args.suite}.csv")
    digest = sha256(args.model)
    samples = []
    for prompt, limit in QWEN if args.suite == "qwen" else MINISTRAL:
        samples.extend(measure(args, prompt, limit, digest))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False,
                                     encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=samples[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
    Path(file.name).replace(out)
    print(out)


if __name__ == "__main__":
    main()
