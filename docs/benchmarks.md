# Benchmarks

What Libellula does with one dense and one mixture-of-experts model, both about twice as large as the RAM of the machine, as each option changes. The numbers describe these files on this machine: they are not a ranking of models or engines.

| Model | File | Budget | TTFT, 23-token prompt | Decode | Peak RSS |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B, dense, BF16 | 51.9 GiB | 2GiB | 50.7 s | 0.060 tokens/s | 2.1 GiB |
| Qwen4 35B A3B, mixture of experts, Q6_K | 49.7 GiB | 8GiB | 3.8 s | 6.46 tokens/s | 7.7 GiB |

## Models

| | Dense | Mixture of experts |
|---|---|---|
| Original model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| GGUF architecture | `muse-glimmer` | `qwen4exp` |
| Repository | [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a) | [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/tree/beca70cfdea28322e3ed11e224848936fb0ccfc6) |
| Revision | `3fd47b689ebdc2e160b537717cae869a85e1811a` | `beca70cfdea28322e3ed11e224848936fb0ccfc6` |
| File | `Muse-Glimmer-1.5-30B-BF16.gguf` | `Qwen4-35B-A3B-Q6_K.gguf` |
| Size | 55,725,521,120 bytes (51.9 GiB) | 53,339,214,112 bytes (49.7 GiB) |
| SHA-256 | `f370c4c7b51cf69b9e53070555a724067efb1e11ac64b324cc17e802dd953e87` | `2b424fdbea8fdc8ca74bd3ebf5b2558c987c33fb083607d331eb07c795fc784d` |
| License | Apache-2.0 | Apache-2.0 |

About 20 GiB of the Qwen4 file is a table of n-gram embeddings that Libellula reads by row, so its size overstates the weights a token needs.

## Setup

- **Libellula** 0.1.0 at commit `cbb4cf10d902fe9d6cc0c709abca36c361f2d9b5`, built with `cargo build --release --locked` and rustc 1.98.1.
- **Machine:** Apple M4 Pro, 12 CPU cores, 24 GB of RAM, internal SSD, macOS 15.5, on AC power.
- **Runs:** one process at a time. After a discarded warm-up, each configuration ran once per round for three rounds, and the rounds started at different points of the list. Tables show the median of three.
- **Not controlled:** other applications were open and 6 to 15 GB of swap was in use, recorded per run in the CSV files. The OS page cache was not cleared, so some reads came from RAM. A few runs slowed down several times over; the raw data keeps them.
- **Prompts:** the short one is "Il sistema solare ha otto pianeti. In ordine di distanza dal Sole sono: Mercurio, Venere," (23 tokens in both models). The long one is 384 tokens; its IDs are in the CSV file.

Every table changes one option of these commands:

```sh
libellula benchmark inference Muse-Glimmer-1.5-30B-BF16.gguf --prompt "$PROMPT" --max-tokens 3 \
  --memory 2GiB --cache 0 --cache-policy pinned --threads 8 --prefill-batch 64 --prefetch --csv
libellula benchmark inference Qwen4-35B-A3B-Q6_K.gguf --prompt "$PROMPT" --max-tokens 32 \
  --memory 8GiB --cache 7GiB --cache-policy lfu --threads 8 --prefill-batch 512 --q8 --csv
```

TTFT is the time to the first token, setup included. Decode is the rate of the tokens after the first. Read is what the process asked of the file in the whole run.

## Dense: Muse Glimmer 1.5 30B

Every configuration generated the same three tokens. Decode is measured on two of them, about 17 s each: a dense model needs every weight for every token, so the storage sets the pace. The weights are BF16, for which `--q8` changes nothing.

### Memory budget

| `--memory` | `--cache` | TTFT | Decode (minimum to maximum) | Read | Peak RSS |
|---|---|---|---|---|---|
| 2GiB | 0 | 50.7 s | 0.060 tokens/s (0.059 to 0.060) | 148.1 GiB | 2.1 GiB |
| 8GiB | 6GiB | 50.9 s | 0.061 tokens/s (0.051 to 0.061) | 136.1 GiB | 6.4 GiB |
| 14GiB | 12GiB | 55.1 s | 0.036 tokens/s (0.034 to 0.057) | 124.1 GiB | 12.3 GiB |

More cache reads less but was not faster here. At 14GiB two runs of three were much slower and one was close to the others; memory pressure from the other applications is the likely cause, not a measured one.

### Threads

| `--threads` | TTFT | Decode |
|---|---|---|
| 4 | 80.5 s | 0.055 tokens/s |
| 8 | 50.7 s | 0.060 tokens/s |
| 12 | 45.7 s | 0.058 tokens/s |

Threads shorten the prompt, where each weight read serves many positions, and barely change decode.

### Reads

| Option | TTFT | Decode |
|---|---|---|
| sequential | 61.7 s | 0.057 tokens/s |
| `--prefetch` (base command) | 50.7 s | 0.060 tokens/s |
| `--adaptive` | 57.1 s | 0.059 tokens/s |

### Prefill batch, 23-token prompt

| `--prefill-batch` | TTFT | Read |
|---|---|---|
| 8 | 78.3 s | 241.9 GiB |
| 64 (23 used) | 50.7 s | 148.1 GiB |

A batch of 8 reads the model three times for this prompt, a batch that holds all of it once.

## Mixture of experts: Qwen4 35B A3B

With the short prompt, every `--q8` configuration generated the same 32 tokens. `--pool` does not quantize activations, so its logits differ slightly: it generated the same first 16 tokens and then different ones.

### Memory budget and cache policy

| `--memory` | `--cache` | Policy | TTFT | Decode | Read | Peak RSS |
|---|---|---|---|---|---|---|
| 1GiB | 512MiB | `lfu` | 3.5 s | 1.99 tokens/s | 105.8 GiB | 2.2 GiB |
| 2GiB | 1GiB | `lfu` | 3.0 s | 1.88 tokens/s | 105.8 GiB | 2.8 GiB |
| 2GiB | 1GiB | `pinned` | 4.7 s | 2.33 tokens/s | 102.0 GiB | 1.8 GiB |
| 2GiB | 1GiB | `adaptive` | 2.1 s | 3.03 tokens/s | 76.4 GiB | 2.5 GiB |
| 4GiB | 3GiB | `lfu` | 3.5 s | 1.80 tokens/s | 105.8 GiB | 4.5 GiB |
| 4GiB | 3GiB | `pinned` | 4.7 s | 2.22 tokens/s | 99.0 GiB | 3.8 GiB |
| 4GiB | 3GiB | `adaptive` | 3.1 s | 5.22 tokens/s | 23.2 GiB | 4.8 GiB |
| 8GiB | 7GiB | `lfu` | 3.8 s | 6.46 tokens/s | 10.9 GiB | 7.7 GiB |
| 8GiB | 7GiB | `lru` | 4.2 s | 5.69 tokens/s | 10.9 GiB | 7.4 GiB |
| 8GiB | 7GiB | `pinned` | 6.7 s | 2.28 tokens/s | 91.2 GiB | 7.1 GiB |
| 8GiB | 7GiB | `adaptive` | 4.1 s | 5.23 tokens/s | 12.1 GiB | 6.6 GiB |
| 12GiB | 11GiB | `lfu` | 3.6 s | 6.57 tokens/s | 9.4 GiB | 7.6 GiB |

With 3 GiB of cache or less, the default `lfu` never hits: each token cycles through more weights than the cache holds and evicts the ones the next token needs. `adaptive` keeps part of them, and at 4GiB reads 4.6 times less and decodes 2.9 times faster. From 7 GiB of cache the experts this prompt uses mostly fit, and more memory changes little.

Peak RSS can exceed `--memory`, which does not cover the tokenizer and metadata.

### Threads

| `--threads` | TTFT | Decode |
|---|---|---|
| 1 | 11.7 s | 2.11 tokens/s |
| 2 | 6.9 s | 3.67 tokens/s |
| 4 | 4.8 s | 5.71 tokens/s |
| 8 | 3.8 s | 6.46 tokens/s |
| 12 | 4.2 s | 4.28 tokens/s |

Twelve threads are slower than eight on this machine, which has 8 performance and 4 efficiency cores.

### Reads and activations

| Option | TTFT | Decode (minimum to maximum) |
|---|---|---|
| sequential reads, `--q8` (base command) | 3.8 s | 6.46 tokens/s (5.96 to 6.85) |
| `--prefetch` | 4.2 s | 6.21 tokens/s (0.53 to 6.75) |
| `--adaptive` | 4.0 s | 6.75 tokens/s (5.44 to 6.83) |
| `--pool` instead of `--q8` | 4.5 s | 5.73 tokens/s (3.56 to 5.80) |

The three ways of reading do not differ beyond the noise when most weights are cached.

### Prefill batch, 384-token prompt

| `--prefill-batch` | TTFT | Prefill | Read |
|---|---|---|---|
| 1 | 45.9 s | 8.4 tokens/s | 67.5 GiB |
| 16 | 38.3 s | 10.1 tokens/s | 46.9 GiB |
| 64 | 47.4 s | 8.1 tokens/s | 57.8 GiB |
| 512 (384 used) | 35.7 s | 10.8 tokens/s | 17.8 GiB |

These runs generate two tokens. Read covers the whole run.

## Raw data

One row per run, warm-up included, as `--csv` prints it, after five columns that identify the run: `axis`, `value`, `round`, `commit` and `swap_used_mib_before`.

- [Muse Glimmer 1.5 30B, BF16](https://github.com/lucas-puerari/libellula/blob/main/docs/benchmarks/muse-glimmer-1.5-30b-bf16.csv)
- [Qwen4 35B A3B, Q6_K](https://github.com/lucas-puerari/libellula/blob/main/docs/benchmarks/qwen4-35b-a3b-q6_k.csv)
