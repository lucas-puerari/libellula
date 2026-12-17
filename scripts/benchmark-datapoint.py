"""Colibri's datapoint workload on three CPU engines, one fresh process per request.

Colibri's c/tools/datapoint.py measures one fixed prompt plus a deterministic
rotation of four prompts (the primary result), each rendered with the Qwen3 chat
template without thinking, greedy, 128 new tokens. This harness reuses those
prompts and adds a 512-token prompt for prefill. Every engine receives the same
token IDs: llama.cpp tokenizes the text segments around the template's special
tokens once, before any timing. Engine order rotates every request.

Only fresh processes are measured, because Libellula has no server mode. The OS page
cache is warm after the first request and is not evicted (that needs root); label
the results warm. Greedy agreement with llama.cpp is the correctness line.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
import sys

from benchlib import LONG, gguf_string, prefix, run, sha256

FIXED = ("Continue this story: The lighthouse keeper climbed the stairs and saw "
         "something impossible in the fog. ")
# c/tools/datapoint.py DEFAULT_ROTATING_PROMPTS, Colibri 2.4.
ROTATING = (
    "Explain how a database transaction can deadlock, give a concrete example, "
    "and compare two practical prevention strategies in detail.",
    "Write a Python function that merges overlapping intervals. Explain its "
    "correctness, time complexity, edge cases, and include two examples.",
    "A service has high median throughput but poor tail latency under load. "
    "Develop a step-by-step investigation plan covering CPU, memory, and storage.",
    "Rispondi in italiano: confronta memoria virtuale e memoria fisica, spiegando "
    "page fault, cache del filesystem e un esempio pratico.",
)
START, END, THINK, UNTHINK = 151644, 151645, 151667, 151668
FIELDS = ("ttft_s", "prefill_tokens_s", "decode_tokens_s", "through_last_id_s", "peak_rss_bytes")


def tokens(args, text):
    row = run([args.llama, args.tokenizer, text, 1, 1])
    return list(map(int, row["prompt_ids"].split("|")))


def thinks(model):
    """Hybrid Qwen3 templates open an empty think block when thinking is off."""
    template = gguf_string(model, "tokenizer.chat_template") or ""
    return "enable_thinking" in template


def chat(args, content, think, total=None):
    """The model's Qwen3 chat template without thinking. Optionally trim to `total` IDs."""
    head = [START] + tokens(args, "user\n" + content)
    tail = [END] + tokens(args, "\n") + [START] + tokens(args, "assistant\n")
    if think:
        tail += [THINK] + tokens(args, "\n\n") + [UNTHINK] + tokens(args, "\n\n")
    if total is not None:
        if len(head) + len(tail) < total:
            raise SystemExit("long prompt too short")
        head = head[:total - len(tail)]
    return head + tail


def requests(args, think):
    out = [("fixed", chat(args, FIXED, think), args.limit)]
    out += [(f"rotating-{i + 1}", chat(args, p, think), args.limit)
            for i, p in enumerate(ROTATING)]
    out.append(("long-512", chat(args, LONG * 8, think, 512), 16))
    return out


def commands(args, model, colibri, ids, limit):
    threads = str(args.threads)
    size = model.stat().st_size
    # Default: the whole file resident. MoE models larger than free RAM pass --cache.
    cache = args.cache if args.cache is not None else (size >> 20) + 64
    memory = cache + 1024
    joined = "|".join(map(str, ids))
    return {
        "libellula": [args.libellula, "benchmark", "inference", model, "--ids", ",".join(map(str, ids)),
                   "--threads", threads, "--max-tokens", limit, "--memory", f"{memory}MiB",
                   "--cache", f"{cache}MiB", "--cache-policy", args.cache_policy,
                   "--prefill-batch", args.prefill_batch, "--q8", "--csv"],
        "llama.cpp": [args.llama, model, "ids:" + joined, threads, limit, "default"],
        "colibri": [sys.executable, Path(__file__).with_name("colibri-cpu.py"), colibri, joined,
                    threads, limit, "--engine", args.engine,
                    *(["--cap", args.colibri_cap] if args.colibri_cap else [])],
    }


def measure(args, model, colibri, writer):
    digest = sha256(model)
    work = requests(args, thinks(model))
    order = list(args.engines)
    outputs = {}
    rows = []
    for round_ in range(1, args.rounds + 1):
        for name, ids, limit in work:
            cmds = commands(args, model, colibri, ids, limit)
            for position, engine in enumerate(order):
                row = run(cmds[engine])
                got = list(map(int, row["ids"].split("|")))
                if row["prompt_ids"].replace(",", "|") != "|".join(map(str, ids)):
                    raise SystemExit(f"{engine} changed the input IDs for {name}")
                # Colibri's reference mode always emits `limit` IDs; the others stop at EOS.
                if outputs.setdefault((engine, name), got) != got:
                    raise SystemExit(f"Unstable greedy output from {engine} on {name}")
                for key in FIELDS:
                    if not math.isfinite(float(row[key])) or float(row[key]) < 0:
                        raise SystemExit(f"Invalid {key} from {engine}")
                sample = dict(model=model.name, sha256=digest, request=name, round=round_,
                              order=position + 1, engine=engine, threads=args.threads,
                              prompt_tokens=len(ids), generated=len(got), limit=limit,
                              **{k: row[k] for k in FIELDS}, ids="|".join(map(str, got)))
                rows.append(sample)
            order = order[1:] + order[:1]
    for sample in rows:
        reference = outputs[(args.reference, sample["request"])]
        sample["prefix_reference"] = prefix(sample["ids"].split("|"), list(map(str, reference)))
        writer.writerow(sample)
    return rows


def summarize(args, rows):
    print(f"\n{rows[0]['model']}  (medians; rotating = Colibri's primary result)")
    print(f"{'engine':10} {'rotating tg':>12} {'fixed tg':>9} {'fixed TTFT ms':>14} "
          f"{'512 pp':>8} {'512 TTFT ms':>12} {'peak RSS MiB':>13} {'prefix vs ' + args.reference:>18}")
    for engine in args.engines:
        mine = [r for r in rows if r["engine"] == engine]
        pick = lambda kind: [r for r in mine if r["request"].startswith(kind)]
        med = lambda subset, key: median([float(r[key]) for r in subset] or [math.nan])
        # Decode needs a second generated token; a run that ends at once has none.
        decoded = lambda subset: [r for r in subset if int(r["generated"]) > 1]
        rot, fixed, long_ = pick("rotating"), pick("fixed"), pick("long")
        agree = [r["prefix_reference"] for r in rot + fixed if r["round"] == 1]
        lengths = [min(r["generated"], r["limit"]) for r in rot + fixed if r["round"] == 1]
        print(f"{engine:10} {med(decoded(rot), 'decode_tokens_s'):12.2f} "
              f"{med(decoded(fixed), 'decode_tokens_s'):9.2f} "
              f"{med(fixed, 'ttft_s') * 1e3:14.1f} {med(long_, 'prefill_tokens_s'):8.1f} "
              f"{med(long_, 'ttft_s') * 1e3:12.1f} "
              f"{max(float(r['peak_rss_bytes']) for r in mine) / 2**20:13.1f} "
              f"{sum(agree):>8}/{sum(lengths)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="+", metavar="MODEL.gguf=COLIBRI_DIR",
                        help="GGUF file and its `coli import --mode link` directory")
    parser.add_argument("--libellula", type=Path, default=Path("target/release/libellula"))
    parser.add_argument("--llama", type=Path, default=Path("target/llama-upstream"))
    parser.add_argument("--engine", type=Path, default=Path(".local/libexec/colibri/qwen36"))
    parser.add_argument("--tokenizer", type=Path, help="GGUF used for tokenization "
                        "(default: the first model; Qwen3 sizes share one vocabulary)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("target/benchmarks/datapoint.csv"))
    parser.add_argument("--engines", default="libellula,llama.cpp,colibri",
                        help="comma-separated subset; greedy agreement uses llama.cpp if "
                        "present, otherwise Colibri")
    parser.add_argument("--cache", type=int, metavar="MiB",
                        help="Libellula weight cache (default: the model file size)")
    parser.add_argument("--cache-policy", default="pinned", choices=["pinned", "lru", "lfu", "adaptive"])
    parser.add_argument("--prefill-batch", type=int, default=64,
                        help="Libellula prompt positions per chunk (1 to 512)")
    parser.add_argument("--colibri-cap", type=int,
                        help="Colibri MoE expert-cache slots per layer (required for MoE)")
    args = parser.parse_args()
    args.engines = args.engines.split(",")
    if not set(args.engines) <= {"libellula", "llama.cpp", "colibri"} or not args.engines:
        raise SystemExit("--engines takes libellula, llama.cpp and colibri")
    args.reference = "llama.cpp" if "llama.cpp" in args.engines else args.engines[-1]

    pairs = [tuple(map(Path, p.split("=", 1))) for p in args.pairs]
    args.tokenizer = args.tokenizer or pairs[0][0]
    for model, colibri in pairs:
        meta = json.loads((colibri / "gguf.json").read_text(encoding="utf-8"))
        if meta["mode"] != "link" or Path(meta["gguf"]).resolve() != model.resolve():
            raise SystemExit(f"{colibri} does not link {model}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "sha256", "request", "round", "order", "engine", "threads",
              "prompt_tokens", "generated", "limit", *FIELDS, "prefix_reference", "ids"]
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for model, colibri in pairs:
            summarize(args, measure(args, model, colibri, writer))
            f.flush()
    print(f"\nRaw samples: {args.output}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
