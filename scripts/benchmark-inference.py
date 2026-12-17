"""Compare uncached CPU and weight cache policies on one local GGUF."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", default="The chemical symbol for gold is")
    parser.add_argument("--max-tokens", type=int, default=6)
    parser.add_argument("--memory-mib", type=int, default=256)
    parser.add_argument("--cache-mib", type=int, default=192)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1 or not 2 <= args.threads <= 64:
        parser.error("expected positive runs and 2 to 64 threads for comparison")

    if not 0 < args.cache_mib < args.memory_mib:
        parser.error("cache must be positive and smaller than total tensor memory")
    # Hashing before measuring gives each case the same opportunity to
    # benefit from the OS page cache. Physical reads are not measured.
    digest = hashlib.sha256()
    with args.model.open("rb") as model:
        for chunk in iter(lambda: model.read(1 << 20), b""):
            digest.update(chunk)
    host = dict(model_sha256=digest.hexdigest(), os=platform.system(),
                release=platform.release(), arch=platform.machine(),
                compiler=subprocess.check_output(["rustc", "-V"], text=True).strip())
    cases = [(1, "off"), (args.threads, "off")]
    # Also compare against a no-cache run with precisely the same streaming
    # allowance. Smaller blocks can change timing even with no cache hits.
    cases.append((args.threads, "matched"))
    cases.extend((args.threads, p) for p in ("pinned", "lru", "lfu", "adaptive"))
    samples = {case: [] for case in cases}
    rows = []
    reference = None
    rng = random.Random(42)
    for run in range(1, args.runs + 1):
        order = cases.copy()
        rng.shuffle(order)
        for threads, policy in order:
            memory = args.memory_mib - (args.cache_mib if policy == "matched" else 0)
            cmd = [str(args.binary), "benchmark", "inference", str(args.model),
                   "--prompt", args.prompt, "--max-tokens", str(args.max_tokens),
                   "--memory", f"{memory}MiB", "--threads", str(threads), "--csv"]
            if policy not in ("off", "matched"):
                cmd.extend(["--cache", f"{args.cache_mib}MiB", "--cache-policy", policy])
            result = subprocess.check_output(cmd, text=True)
            row, = csv.DictReader(io.StringIO(result))
            signature = (row["prompt_ids"], row["ids"],
                         int(row["bytes_read"]) + int(row["cache_bytes_saved"]))
            if reference is None:
                reference = signature
            if (signature != reference or int(row["cache_used"]) > int(row["cache_bytes"])
                    or int(row["memory_bytes"]) != memory << 20):
                raise SystemExit(f"Token or weight accounting mismatch in {cmd}")
            samples[threads, policy].append(row)
            rows.append(dict(**host, run=run, policy=policy, **row))
            print(f"{len(rows)}/{len(cases)*args.runs} {threads} {policy} "
                  f"{int(row['elapsed_ns'])/1e9:.3f} s", flush=True)

    expected = samples[args.threads, "matched"][0]["block_budget"]
    if any(row["block_budget"] != expected for row in rows if row["policy"] != "off"):
        raise SystemExit("Unequal streaming budgets in matched comparison")
    target = Path(os.getenv("CARGO_TARGET_DIR", "target")) / "benchmarks/inference.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False, newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(out.name, target)
    print("threads policy   elapsed_s ttft_s prefill_t/s decode_t/s read_GiB")
    for (threads, policy), values in samples.items():
        def mid(field):
            return median(float(v[field]) for v in values)
        print(f"{threads:7} {policy:8} {mid('elapsed_ns')/1e9:9.3f} {mid('ttft_ns')/1e9:6.3f} "
              f"{mid('prefill_tokens_s'):11.2f} {mid('decode_tokens_s'):10.2f} "
              f"{mid('bytes_read')/2**30:8.2f}")
    print(target)


if __name__ == "__main__":
    main()
