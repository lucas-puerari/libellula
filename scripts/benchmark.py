"""Run each case in a fresh release process and preserve the original samples."""
import argparse
import csv
import itertools
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-q4-k", action="store_true")
    mode.add_argument("--compare-kernels", action="store_true")
    mode.add_argument("--compare-io", action="store_true")
    mode.add_argument("--compare-adaptive", action="store_true")
    args = parser.parse_args()
    rows = os.getenv("ROWS", "2048")
    cols = os.getenv("COLS", "2048")
    runs = os.getenv("RUNS", "63" if args.compare_adaptive else "31")
    warmup = os.getenv("WARMUP", "0" if args.compare_adaptive else "3")
    budgets = os.getenv("BUDGETS", "64KiB 1MiB 16MiB").split()
    if not budgets:
        raise SystemExit("BUDGETS must include at least one size")
    formats = ["f32", "q4_0", "q4_k", "q6_k", "affine32", "affine64", "affine128"]
    variants = [(fmt, "auto") for fmt in formats]
    filename = "matvec.csv"
    if args.compare_kernels:
        variants = list(itertools.product(formats[1:], ["scalar", "auto"]))
        filename = "kernels.csv"
    elif args.compare_q4_k:
        filename = "q4-k.csv"
        variants = [("q4_k", "scalar"), ("q4_k", "auto")]
    policies = ["sequential"]
    if args.compare_io or args.compare_adaptive:
        policies.append("prefetch")
        filename = "io.csv"
    if args.compare_adaptive:
        policies.append("adaptive")
        filename = "adaptive.csv"
    cases = list(itertools.product(budgets, ["ram", "file"], variants, policies))
    # Avoid always measuring the same format first. Keep order reproducible.
    random.Random(42).shuffle(cases)
    host = dict(os=platform.system(), os_release=platform.release(),
                arch=platform.machine(),
                compiler=subprocess.check_output(["rustc", "-V"], text=True).strip())
    results = []
    for order, (budget, source, (fmt, kernel), policy) in enumerate(cases, 1):
        command = [str(args.binary), "benchmark", "matvec", "--format", fmt, "--kernel", kernel,
                   "--source", source, "--rows", rows, "--cols", cols,
                   "--memory", budget, "--warmup", warmup, "--runs", runs, "--csv"]
        if policy != "sequential":
            command.append("--" + policy)
        output = subprocess.check_output(command, text=True)
        record, = csv.DictReader(output.splitlines())
        results.append(dict(order=order, **host, **record))

    output_dir = Path("target/benchmarks")
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output_dir, newline="", delete=False) as out:
        writer = csv.DictWriter(out, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    destination = output_dir / filename
    Path(out.name).replace(destination)
    print(f"{rows} x {cols} | {warmup} warmup + {runs} verified runs per case")
    if args.compare_io or args.compare_adaptive:
        if args.compare_adaptive:
            report_adaptive(results)
        else:
            report_io(results)
        print(f"Raw samples and summary: {destination}")
        print("Phase times can overlap. File reads may hit the OS cache.")
        return
    print("Source  Budget KiB   Format     Kernel    p50 ms    p95 ms    GB/s   GFLOP/s  Tensor KiB  RSS MiB")
    for row in sorted(results, key=lambda x: (x["source"], int(x["budget_bytes"]), int(x["p50_ns"]))):
        rss = row["process_peak_rss_bytes"]
        memory = f"{int(rss)/2**20:.2f}" if rss else "n/a"
        print(f'{row["source"]:<7} {int(row["budget_bytes"])/1024:10g}   '
              f'{row["format"]:<9}  {row["kernel"]:<6} {int(row["p50_ns"])/1e6:7.3f}   '
              f'{int(row["p95_ns"])/1e6:7.3f}  {float(row["effective_gb_s"]):6.2f}   '
              f'{float(row["logical_gflops"]):7.2f}  '
              f'{int(row["planned_peak_bytes"])/1024:10.1f}  {memory:>7}')
    print(f"Raw samples and summary: {destination}")
    print("Rates use median end-to-end latency. File reads may hit the OS cache.")


def report_adaptive(results):
    groups = {}
    for row in results:
        key = row["source"], int(row["budget_bytes"]), row["format"]
        groups.setdefault(key, {})[row["io_policy"]] = row
    print("Mean ms including measured trials. Last column counts actual prefetched operations.")
    print("Source  Budget KiB   Format      Seq ms   Pre ms  Adapt ms   Preferred   Prefetched")
    for (source, budget, fmt), modes in sorted(groups.items()):
        def mean_ms(policy):
            samples = modes[policy]["samples_ns"].split("|")
            return sum(map(int, samples)) / len(samples) / 1e6

        adaptive = modes["adaptive"]
        choice = "prefetch" if adaptive["buffers"] == "2" else "sequential"
        ahead = f'{mean_ms("prefetch"):.3f}' if modes["prefetch"]["buffers"] == "2" else "n/a"
        print(f'{source:<7} {budget / 1024:10g}   {fmt:<9} {mean_ms("sequential"):8.3f} '
              f'{ahead:>8} {mean_ms("adaptive"):9.3f}   {choice:<10}  '
              f'{adaptive["prefetch_runs"]:>4}/{adaptive["runs"]}')


def report_io(results):
    def key(r):
        return r["source"], int(r["budget_bytes"]), r["format"]

    baseline = {key(r): r for r in results if r["prefetch"] == "false"}
    print("Source  Budget KiB   Format      Seq ms   Pre ms   Speedup   Read ms  Compute ms  Overlap ms")
    for row in sorted(results, key=key):
        if row["prefetch"] == "false":
            continue
        source, budget, fmt = key(row)
        single = int(baseline[key(row)]["p50_ns"]) / 1e6
        print(f"{source:<7} {budget / 1024:10g}   {fmt:<9} {single:8.3f}", end="")
        if row["buffers"] == "1":
            print("   sequential fallback")
            continue
        ahead = int(row["p50_ns"]) / 1e6
        print(f' {ahead:8.3f} {single / ahead:8.2f}x'
              f' {int(row["read_p50_ns"]) / 1e6:9.3f}'
              f' {int(row["compute_p50_ns"]) / 1e6:11.3f}'
              f' {int(row["overlap_p50_ns"]) / 1e6:11.3f}')


if __name__ == "__main__":
    main()
