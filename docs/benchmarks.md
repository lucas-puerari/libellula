# Benchmarks

What to expect from Libellula on a laptop with 24 GB of RAM. Mixture-of-experts and dense models use memory in different ways, so each kind has its own part. The numbers describe these files on this machine: they are not a general ranking of models or engines.

- [Mixture-of-experts models](#mixture-of-experts-models)
- [Dense models](#dense-models)
- [Reproduce](#reproduce)

## Mixture-of-experts models

Each token uses a few experts, so a model can be much larger than RAM and still be usable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/moe-dark.svg">
  <img src="benchmarks/moe-light.svg" alt="File size and decode speed of four mixture-of-experts models with an 8 GiB memory budget; the table below has the values" width="820">
</picture>

<details>
<summary>Exact values</summary>

| Model | File | First token | Decode | Peak RSS |
|---|---|---|---|---|
| Gemma 4 26B A4B Q4_K_M | 15.8 GiB | 4.0 s | 7.78 tokens/s | 7.0 GiB |
| Qwen3 30B A3B Q4_K_M | 17.3 GiB | 2.6 s | 15.1 tokens/s | 7.0 GiB |
| Qwen4 35B A3B Q6_K | 49.7 GiB | 4.2 s | 7.17 tokens/s | 7.0 GiB |
| GLM-4.5-Air Q4_K_M | 68.0 GiB | 14.7 s | 1.40 tokens/s | 8.8 GiB |

`--memory 8GiB --cache 7GiB`, 8 threads and the default cache policy, `adaptive`.

</details>

**Suggested options:** `--memory 8GiB` for the 26B to 35B models, one thread per performance core, `--q8`, and the defaults for the rest.

### Cache policy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/moe-policy-dark.svg">
  <img src="benchmarks/moe-policy-light.svg" alt="Decode speed of four mixture-of-experts models with the adaptive and lfu cache policies at 4, 8 and 12 GiB; the table below has the values" width="820">
</picture>

When a token needs more weights than the cache holds, `lfu` evicts what the next token is about to use. `adaptive` keeps part of it: at 4GiB it is 2.7 to 2.9 times faster on Gemma 4 and Qwen4 and 1.3 times on GLM-4.5-Air, where it is also 2.5 times faster at 8GiB. Qwen3 at 4GiB is the exception: `lfu` was 24% faster. With enough memory the two are close.

<details>
<summary>Every measurement</summary>

| Model | `--memory` | Policy | TTFT | Decode | Minimum to maximum | Read | Peak RSS |
|---|---|---|---|---|---|---|---|
| Gemma 4 26B A4B | 4GiB | `lfu` | 3.4 s | 2.17 tokens/s | 2.03 to 2.20 | 107.9 GiB | 5.0 GiB |
| Gemma 4 26B A4B | 4GiB | `adaptive` | 3.1 s | 5.79 tokens/s | 5.72 to 6.05 | 26.7 GiB | 4.9 GiB |
| Gemma 4 26B A4B | 8GiB | `lfu` | 3.8 s | 7.92 tokens/s | 7.91 to 8.17 | 10.0 GiB | 7.7 GiB |
| Gemma 4 26B A4B | 8GiB | `adaptive` | 4.0 s | 7.78 tokens/s | 7.76 to 7.85 | 11.5 GiB | 7.0 GiB |
| Gemma 4 26B A4B | 12GiB | `lfu` | 4.0 s | 8.05 tokens/s | 7.91 to 8.33 | 8.9 GiB | 7.8 GiB |
| Gemma 4 26B A4B | 12GiB | `adaptive` | 4.1 s | 8.70 tokens/s | 7.94 to 8.73 | 8.9 GiB | 8.4 GiB |
| Qwen3 30B A3B | 4GiB | `lfu` | 2.0 s | 15.8 tokens/s | 14.6 to 16.1 | 19.2 GiB | 4.4 GiB |
| Qwen3 30B A3B | 4GiB | `adaptive` | 1.3 s | 12.8 tokens/s | 10.9 to 13.7 | 19.2 GiB | 4.4 GiB |
| Qwen3 30B A3B | 8GiB | `lfu` | 2.6 s | 13.1 tokens/s | 12.7 to 16.3 | 10.2 GiB | 7.4 GiB |
| Qwen3 30B A3B | 8GiB | `adaptive` | 2.6 s | 15.1 tokens/s | 14.0 to 15.7 | 11.2 GiB | 7.0 GiB |
| Qwen3 30B A3B | 12GiB | `lfu` | 2.6 s | 16.4 tokens/s | 16.1 to 17.4 | 8.8 GiB | 8.1 GiB |
| Qwen3 30B A3B | 12GiB | `adaptive` | 2.6 s | 17.8 tokens/s | 16.7 to 18.6 | 8.8 GiB | 8.4 GiB |
| Qwen4 35B A3B | 4GiB | `lfu` | 4.0 s | 1.88 tokens/s | 1.78 to 1.90 | 105.8 GiB | 5.5 GiB |
| Qwen4 35B A3B | 4GiB | `adaptive` | 2.9 s | 5.44 tokens/s | 4.95 to 5.78 | 23.2 GiB | 5.6 GiB |
| Qwen4 35B A3B | 8GiB | `lfu` | 4.1 s | 7.07 tokens/s | 6.59 to 7.53 | 10.9 GiB | 7.5 GiB |
| Qwen4 35B A3B | 8GiB | `adaptive` | 4.2 s | 7.17 tokens/s | 7.14 to 7.35 | 12.1 GiB | 7.0 GiB |
| Qwen4 35B A3B | 12GiB | `lfu` | 4.3 s | 7.30 tokens/s | 6.83 to 7.51 | 9.4 GiB | 7.6 GiB |
| Qwen4 35B A3B | 12GiB | `adaptive` | 4.5 s | 7.16 tokens/s | 6.97 to 7.37 | 9.4 GiB | 7.8 GiB |
| GLM-4.5-Air | 4GiB | `lfu` | 13.2 s | 0.77 tokens/s | 0.76 to 0.80 | 275.8 GiB | 6.0 GiB |
| GLM-4.5-Air | 4GiB | `adaptive` | 15.3 s | 1.00 tokens/s | 0.93 to 1.00 | 192.2 GiB | 6.1 GiB |
| GLM-4.5-Air | 8GiB | `lfu` | 13.6 s | 0.57 tokens/s | 0.52 to 0.58 | 275.8 GiB | 8.9 GiB |
| GLM-4.5-Air | 8GiB | `adaptive` | 14.7 s | 1.40 tokens/s | 1.36 to 1.45 | 116.5 GiB | 8.8 GiB |
| GLM-4.5-Air | 12GiB | `lfu` | 14.8 s | 1.35 tokens/s | 1.18 to 1.44 | 106.5 GiB | 10.9 GiB |
| GLM-4.5-Air | 12GiB | `adaptive` | 15.0 s | 1.31 tokens/s | 1.26 to 1.42 | 95.2 GiB | 10.6 GiB |

- `lfu` never hits on Gemma 4 and Qwen4 at 4GiB, nor on GLM-4.5-Air at 4GiB and 8GiB.
- On Qwen3 at 4GiB the two policies read the same amount, so the cache does not explain the difference. An earlier session measured them as equal there; the cause is not known.
- GLM-4.5-Air gains nothing from 12GiB over 8GiB, although it reads less.

</details>

### Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/moe-memory-dark.svg">
  <img src="benchmarks/moe-memory-light.svg" alt="Decode speed and data read of Qwen4 35B A3B by memory budget, for the adaptive, lfu and pinned policies; the table below has the values" width="820">
</picture>

More memory helps until the experts a prompt uses fit, at about 7 GiB of cache here. After that it changes little.

<details>
<summary>Every measurement</summary>

| `--memory` | `--cache` | Policy | TTFT | Decode | Read | Peak RSS |
|---|---|---|---|---|---|---|
| 1GiB | 512MiB | `lfu` | 2.6 s | 2.04 tokens/s | 105.8 GiB | 2.3 GiB |
| 1GiB | 512MiB | `adaptive` | 4.0 s | 1.90 tokens/s | 91.0 GiB | 2.5 GiB |
| 2GiB | 1GiB | `lfu` | 2.4 s | 1.96 tokens/s | 105.8 GiB | 3.1 GiB |
| 2GiB | 1GiB | `pinned` | 4.0 s | 1.74 tokens/s | 102.0 GiB | 3.1 GiB |
| 2GiB | 1GiB | `adaptive` | 2.5 s | 2.17 tokens/s | 76.4 GiB | 3.4 GiB |
| 4GiB | 3GiB | `lfu` | 3.1 s | 1.82 tokens/s | 105.8 GiB | 5.1 GiB |
| 4GiB | 3GiB | `pinned` | 4.3 s | 1.99 tokens/s | 99.0 GiB | 4.6 GiB |
| 4GiB | 3GiB | `adaptive` | 3.4 s | 5.66 tokens/s | 23.2 GiB | 5.2 GiB |
| 8GiB | 7GiB | `lfu` | 4.1 s | 7.13 tokens/s | 10.9 GiB | 7.8 GiB |
| 8GiB | 7GiB | `lru` | 3.8 s | 7.25 tokens/s | 10.9 GiB | 7.7 GiB |
| 8GiB | 7GiB | `pinned` | 6.0 s | 2.09 tokens/s | 91.2 GiB | 6.9 GiB |
| 8GiB | 7GiB | `adaptive` | 4.3 s | 7.06 tokens/s | 12.1 GiB | 7.2 GiB |
| 12GiB | 11GiB | `lfu` | 3.4 s | 6.96 tokens/s | 9.4 GiB | 8.0 GiB |
| 12GiB | 11GiB | `adaptive` | 3.6 s | 6.96 tokens/s | 9.4 GiB | 8.0 GiB |

Peak RSS can exceed `--memory`, which does not cover the tokenizer and metadata.

</details>

### Threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/moe-threads-dark.svg">
  <img src="benchmarks/moe-threads-light.svg" alt="Decode speed and time to first token of Qwen4 35B A3B from 1 to 12 threads; the table below has the values" width="820">
</picture>

Use one thread per performance core, or fewer if other programs are busy. Threads share each step and wait for the slowest one, so a thread without a free core delays the others. Here 12 threads on 12 cores, two of them busy with other programs, decode 14 times slower than 8.

<details>
<summary>Every measurement</summary>

| `--threads` | TTFT | Decode |
|---|---|---|
| 1 | 11.7 s | 2.32 tokens/s |
| 2 | 7.0 s | 4.11 tokens/s |
| 4 | 5.0 s | 6.44 tokens/s |
| 8 | 4.3 s | 7.06 tokens/s |
| 12 | 11.9 s | 0.51 tokens/s |

</details>

### Prefill batch and reads

A batch that holds the whole prompt, the default up to 512 tokens, reads the least and gives the first token soonest. With experts mostly in cache, the ways of reading do not differ beyond the noise.

<details>
<summary>Every measurement</summary>

Prefill batch, Qwen4 35B A3B, 384-token prompt and two generated tokens:

| `--prefill-batch` | TTFT | Prefill | Read |
|---|---|---|---|
| 1 | 41.0 s | 9.4 tokens/s | 43.6 GiB |
| 16 | 35.1 s | 11.0 tokens/s | 42.3 GiB |
| 64 | 41.6 s | 9.3 tokens/s | 32.3 GiB |
| 512 (384 used) | 32.1 s | 12.0 tokens/s | 18.2 GiB |

Reads and activations, Qwen4 35B A3B:

| Option | TTFT | Decode (minimum to maximum) |
|---|---|---|
| sequential reads, `--q8` (base command) | 4.3 s | 7.06 tokens/s (6.99 to 7.06) |
| `--prefetch` | 4.2 s | 6.83 tokens/s (6.74 to 7.26) |
| `--adaptive` | 4.4 s | 6.98 tokens/s (6.82 to 7.08) |
| `--pool` instead of `--q8` | 5.4 s | 5.91 tokens/s (5.76 to 5.92) |

</details>

### Other engines

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/moe-engines-dark.svg">
  <img src="benchmarks/moe-engines-light.svg" alt="Decode speed and time to first token of Libellula, llama.cpp and Colibrì on two mixture-of-experts models; the tables below have the values" width="820">
</picture>

On the model that does not fit in RAM, Libellula decodes 1.7 times faster than llama.cpp. On the one that fits, llama.cpp decodes 1.7 times faster than Libellula, and Libellula 1.9 times faster than Colibrì. Libellula starts sooner than llama.cpp in both cases, because it does not load the model first: a run of 128 tokens on Qwen3 took 7.8 s in all with Libellula, 10.0 s with llama.cpp and 13.0 s with Colibrì.

<details>
<summary>Every measurement</summary>

GLM-4.5-Air, 32 generated tokens:

| Engine | First token | Decode | Minimum to maximum | Peak RSS | Private memory |
|---|---|---|---|---|---|
| llama.cpp, mmap | 63.9 s | 0.76 tokens/s | 0.76 to 0.78 | 16.2 GiB | 0.2 GiB |
| Libellula, `--memory 4GiB` | 14.6 s | 0.92 tokens/s | 0.89 to 0.95 | 6.2 GiB | 3.9 GiB |
| Libellula, `--memory 8GiB` | 14.7 s | 1.33 tokens/s | 1.28 to 1.34 | 8.6 GiB | 8.3 GiB |

Qwen3 30B A3B, 128 generated tokens, the three engines in one session:

| Engine | First token | Decode | Minimum to maximum | Peak RSS | Private memory |
|---|---|---|---|---|---|
| Colibrì, `RAM_GB=8` | 1.6 s | 11.4 tokens/s | 11.2 to 11.4 | 4.9 GiB | 4.9 GiB |
| Colibrì, 52 slots per layer | 1.9 s | 10.3 tokens/s | 9.9 to 11.2 | 7.3 GiB | 7.6 GiB |
| llama.cpp, mmap | 6.7 s | 38.4 tokens/s | 22.5 to 39.7 | 16.9 GiB | 0.1 GiB |
| Libellula, `--memory 8GiB` | 1.5 s | 22.1 tokens/s | 19.9 to 22.2 | 7.5 GiB | 7.6 GiB |

Qwen3 30B A3B, 128 generated tokens, another session with more configurations:

| Engine | First token | Decode | Minimum to maximum | Peak RSS | Private memory |
|---|---|---|---|---|---|
| llama.cpp, mmap | 10.1 s | 25.8 tokens/s | 23.3 to 32.1 | 14.4 GiB | 0.1 GiB |
| llama.cpp, repacked weights | 54.9 s | 13.3 tokens/s | 9.6 to 14.7 | 14.5 GiB | 17.2 GiB |
| Libellula, `--memory 4GiB` | 1.5 s | 14.0 tokens/s | 12.2 to 14.2 | 4.7 GiB | 3.4 GiB |
| Libellula, `--memory 8GiB` | 2.4 s | 18.0 tokens/s | 9.8 to 20.4 | 7.4 GiB | 7.6 GiB |
| Libellula, `--memory 12GiB` | 2.5 s | 21.7 tokens/s | 21.1 to 23.0 | 9.1 GiB | 10.3 GiB |

- Compare engines within one session only: on Qwen3 Libellula with 8GiB decoded at 18.0 tokens/s in one and 22.1 in the other, and llama.cpp at 25.8 and 38.4.
- The Qwen3 sessions generate 128 tokens and the tables above 32, on another day, so their speeds differ.
- Repacking, the default of llama.cpp, copies the weights into private memory. On Qwen3 that pushed the machine into swap; on GLM-4.5-Air it was not tried, because 68 GiB do not fit.
- The resident memory of llama.cpp is almost all page cache, which the system can take back. Private memory leaves it out.
- With `RAM_GB=8` Colibrì sized its cache below the limit. 52 slots per layer bring it to the memory of Libellula.
- All engines generated the same text, except llama.cpp with repacked weights, whose tokens differ from the 27th.

</details>

## Dense models

Each token uses every weight, so speed depends on whether the model fits in the cache. What does not fit is read again for every token.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/dense-dark.svg">
  <img src="benchmarks/dense-light.svg" alt="File size and decode speed of four dense models with an 8 GiB memory budget; the table below has the values" width="820">
</picture>

<details>
<summary>Exact values</summary>

| Model | File | First token | Decode | Peak RSS |
|---|---|---|---|---|
| Ministral 3 3B Instruct Q4_K_M | 2.0 GiB | 0.3 s | 73.8 tokens/s | 2.1 GiB |
| Gemma 4 31B Q4_K_M | 17.1 GiB | 8.6 s | 0.24 tokens/s | 7.9 GiB |
| Qwen3 32B Q4_K_M | 18.4 GiB | 7.9 s | 0.28 tokens/s | 7.3 GiB |
| Muse Glimmer 1.5 30B BF16 | 51.9 GiB | 50.9 s | 0.061 tokens/s | 6.4 GiB |

`--memory 8GiB --cache 7GiB`, 8 threads and the default cache policy, `pinned`. Muse Glimmer uses 6 GiB of cache and three generated tokens.

</details>

**Suggested options:** more `--memory` than the size of the file if RAM allows, one thread per performance core, `--q8`, `--prefetch`, and `--prefill-batch` as long as the prompt, up to 512.

### Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/dense-memory-dark.svg">
  <img src="benchmarks/dense-memory-light.svg" alt="Decode speed and data read of Gemma 4 31B and Qwen3 32B at 4, 8 and 12 GiB; the table below has the values" width="820">
</picture>

Below the size of the file, more memory reads less but did not add speed.

<details>
<summary>Every measurement</summary>

| Model | `--memory` | Policy | TTFT | Decode | Minimum to maximum | Read | Peak RSS |
|---|---|---|---|---|---|---|---|
| Ministral 3 3B Instruct | 4GiB | `pinned` | 0.3 s | 72.3 tokens/s | 64.9 to 75.1 | 2.0 GiB | 2.1 GiB |
| Ministral 3 3B Instruct | 8GiB | `pinned` | 0.3 s | 73.8 tokens/s | 69.1 to 76.3 | 2.0 GiB | 2.1 GiB |
| Ministral 3 3B Instruct | 12GiB | `pinned` | 0.4 s | 68.9 tokens/s | 67.9 to 72.7 | 2.0 GiB | 2.1 GiB |
| Gemma 4 31B | 4GiB | `pinned` | 7.5 s | 0.22 tokens/s | 0.22 to 0.23 | 115.4 GiB | 4.2 GiB |
| Gemma 4 31B | 8GiB | `pinned` | 8.6 s | 0.24 tokens/s | 0.24 to 0.26 | 87.4 GiB | 7.9 GiB |
| Gemma 4 31B | 12GiB | `pinned` | 9.3 s | 0.22 tokens/s | 0.22 to 0.24 | 59.4 GiB | 11.3 GiB |
| Qwen3 32B | 4GiB | `pinned` | 7.2 s | 0.26 tokens/s | 0.26 to 0.26 | 122.9 GiB | 4.0 GiB |
| Qwen3 32B | 8GiB | `pinned` | 7.9 s | 0.28 tokens/s | 0.25 to 0.31 | 94.9 GiB | 7.3 GiB |
| Qwen3 32B | 12GiB | `pinned` | 8.9 s | 0.22 tokens/s | 0.21 to 0.24 | 66.9 GiB | 11.2 GiB |

Muse Glimmer 1.5 30B:

| `--memory` | `--cache` | TTFT | Decode (minimum to maximum) | Read | Peak RSS |
|---|---|---|---|---|---|
| 2GiB | 0 | 50.7 s | 0.060 tokens/s (0.059 to 0.060) | 148.1 GiB | 2.1 GiB |
| 8GiB | 6GiB | 50.9 s | 0.061 tokens/s (0.051 to 0.061) | 136.1 GiB | 6.4 GiB |
| 14GiB | 12GiB | 55.1 s | 0.036 tokens/s (0.034 to 0.057) | 124.1 GiB | 12.3 GiB |

- The files of Gemma 4 31B and Qwen3 32B are smaller than the RAM, so repeated reads may come from the OS page cache, and a smaller budget leaves it more room. The runs do not measure how much came from that cache, so this is a likely cause, not a verified one.
- On Muse Glimmer at 14GiB two runs of three were much slower and one was close to the others; memory pressure from the other applications is the likely cause, not a measured one.

</details>

### Threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/dense-threads-dark.svg">
  <img src="benchmarks/dense-threads-light.svg" alt="Time to first token and decode speed of Muse Glimmer 1.5 30B with 4, 8 and 12 threads; the table below has the values" width="820">
</picture>

Each weight read serves many positions of the prompt, so threads help there. Decode waits for the storage.

<details>
<summary>Every measurement</summary>

| `--threads` | TTFT | Decode |
|---|---|---|
| 4 | 80.5 s | 0.055 tokens/s |
| 8 | 50.7 s | 0.060 tokens/s |
| 12 | 45.7 s | 0.058 tokens/s |

</details>

### Prefill batch and reads

A batch that holds the whole prompt reads the model once for it. `--prefetch` helps a little.

<details>
<summary>Every measurement</summary>

Prefill batch, Muse Glimmer 1.5 30B, 23-token prompt:

| `--prefill-batch` | TTFT | Read |
|---|---|---|
| 8 | 78.3 s | 241.9 GiB |
| 64 (23 used) | 50.7 s | 148.1 GiB |

Reads, Muse Glimmer 1.5 30B. Its weights are BF16, for which `--q8` changes nothing:

| Option | TTFT | Decode |
|---|---|---|
| sequential | 61.7 s | 0.057 tokens/s |
| `--prefetch` (base command) | 50.7 s | 0.060 tokens/s |
| `--adaptive` | 57.1 s | 0.059 tokens/s |

</details>

### Other engines

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/dense-engines-dark.svg">
  <img src="benchmarks/dense-engines-light.svg" alt="Decode speed and time to first token of Libellula and llama.cpp on Ministral 3 3B; the table below has the values" width="820">
</picture>

With every weight in memory only the compute kernels count, and those of llama.cpp are faster: by 35% with its default, repacked weights, by 20% without.

<details>
<summary>Every measurement</summary>

Ministral 3 3B, 128 generated tokens, medians of five runs:

| Engine | First token | Decode | Minimum to maximum | Peak RSS | Private memory |
|---|---|---|---|---|---|
| llama.cpp, mmap | 0.4 s | 64.3 tokens/s | 63.1 to 64.8 | 2.1 GiB | 0.1 GiB |
| llama.cpp, repacked weights | 1.1 s | 72.1 tokens/s | 70.9 to 72.7 | 4.1 GiB | 2.1 GiB |
| Libellula, `--memory 4GiB` | 0.3 s | 53.5 tokens/s | 52.1 to 54.1 | 2.1 GiB | 2.1 GiB |

- The engines generate the same first 48 tokens. At the 49th the two best tokens are almost tied, and rounding the activations to 8 bits swaps them. With `--pool`, which does not round them, Libellula picks the token of llama.cpp.
- No dense model larger than RAM was compared.

</details>

## Reproduce

Medians of three runs on an Apple M4 Pro with macOS 15.5. Other applications were open and the OS page cache was not cleared.

<details>
<summary>Method and commands</summary>

- **Libellula** 0.1.0, built with `cargo build --release --locked` and rustc 1.98.1: commit `bb6433dcc132dc4a447aba3cd85a8e6ccf1666ac` for mixture of experts, `6fa17c4334046a1eb33ee03b9119e39b30373e14` for the dense models and `cbb4cf10d902fe9d6cc0c709abca36c361f2d9b5` for Muse Glimmer.
- **Machine:** Apple M4 Pro, 12 CPU cores, 24 GB of RAM, internal SSD, macOS 15.5, on AC power.
- **Runs:** one process at a time. After a discarded warm-up, each configuration ran once per round for three rounds, and the rounds started at different points of the list. Tables show the median of three.
- **Other programs:** they used about two of the twelve cores during the mixture-of-experts runs. A run started when they used less than 1.8 cores and was discarded and repeated, whatever its speed, if they averaged more than 2.5 while it ran (1.8 for Gemma 4 and Qwen3). System work done for the run itself, such as file reads, counts as other programs. The dense runs had no such check.
- **Not controlled:** 6 to 18 GB of swap was in use, recorded per run in the CSV files. The OS page cache was not cleared, so some reads came from RAM. A few dense runs slowed down several times over; the raw data keeps them.
- **Prompts:** the short one is "Il sistema solare ha otto pianeti. In ordine di distanza dal Sole sono: Mercurio, Venere," (23 to 27 tokens, depending on the model). The long one is 384 tokens; its IDs are in the CSV file.
- **Terms:** TTFT is the time to the first token, setup included. Decode is the rate of the tokens after the first. Read is what the process asked of the file in the whole run.
- **Outputs:** each model generated the same tokens in every configuration, except Qwen4 with `--pool`. That option does not quantize activations, so its logits differ slightly: it gave the same first 16 tokens and then different ones.
- **Dense decode** is measured on few tokens: two for Muse Glimmer, about 17 s each, and seven for Gemma 4 31B and Qwen3 32B.

Instruct models get the prompt as it is, without their chat format: that can degrade the text, not the speed.

The comparison runs these commands for `4GiB`, `8GiB` and `12GiB`, with 1 GiB less of cache:

```sh
# Dense; Gemma 4 31B and Qwen3 32B generate 8 tokens, Ministral 3 32.
libellula benchmark inference "$MODEL" --prompt "$PROMPT" --max-tokens 8 \
  --memory 8GiB --cache 7GiB --cache-policy pinned --threads 8 --prefill-batch 64 --prefetch --q8 --csv
# Mixture of experts, with the policies adaptive (the default) and lfu.
libellula benchmark inference "$MODEL" --prompt "$PROMPT" --max-tokens 32 \
  --memory 8GiB --cache 7GiB --cache-policy adaptive --threads 8 --prefill-batch 512 --q8 --csv
```

The Qwen4 and Muse Glimmer tables that vary one option start from these commands:

```sh
libellula benchmark inference Muse-Glimmer-1.5-30B-BF16.gguf --prompt "$PROMPT" --max-tokens 3 \
  --memory 2GiB --cache 0 --cache-policy pinned --threads 8 --prefill-batch 64 --prefetch --csv
libellula benchmark inference Qwen4-35B-A3B-Q6_K.gguf --prompt "$PROMPT" --max-tokens 32 \
  --memory 8GiB --cache 7GiB --cache-policy adaptive --threads 8 --prefill-batch 512 --q8 --csv
```

</details>

<details>
<summary>Other engines: versions, settings and commands</summary>

- **Libellula:** commit `4a91e237e5c6c4ccb51cb468770cbfdaa426c4ed`, and `bb6433dcc132dc4a447aba3cd85a8e6ccf1666ac` for GLM-4.5-Air, with `--threads 8 --q8`; `--cache-policy adaptive --prefill-batch 512`, now the defaults, for mixture of experts; `--cache-policy pinned --prefill-batch 64 --prefetch` for Ministral 3. `--cache` is 1 GiB less than `--memory`.
- **llama.cpp:** commit `3be4d10d9b05bdd1ba0141400b40c03b48be4889`, a release build for the CPU with `GGML_NATIVE=ON` and Metal, BLAS and Accelerate off. A small program calls its library: greedy choice, 8 threads, `n_gpu_layers = 0`, and `use_extra_bufts` false for "mmap" or true for "repacked weights". The first token includes loading the model. One line of its source was changed, the lookup table for GELU, which these models do not use.
- **Colibrì:** commit `3f367b9bd0b426db1856948c0df94219e1b1a0b7` (2.4.0), built with `make qwen36 ARCH=native` and libomp 23.1.8. Its GLM engine was not tried.
- **Machine:** the one above, CPU only. llama.cpp and Colibrì also have GPU backends, which were not measured and could change the result.
- **Runs:** three rounds after a warm-up, five for Ministral 3, with the engines in a different order each time. The GLM-4.5-Air runs followed the rule above on other programs. The others waited for an idle CPU (85%), for a limited time. In the sessions "ministral" and "qwen3" a run was repeated, up to four times, if the CPU was busy right after it; the CSV file keeps the last attempt. Two Ministral 3 sessions were replaced: one ran beside a virtual machine that used two cores, one had three rounds with overlapping ranges.

```sh
python3 coli import Qwen3-30B-A3B-Q4_K_M.gguf --out qwen3.colibri
# 0 sizes the cache from RAM_GB; 52 sets the slots per layer, without RAM_GB.
SNAP=qwen3.colibri RAM_GB=8 OMP_NUM_THREADS=8 N_NEW=128 SEED=1 ./qwen36 0 4 prompt.txt
```

</details>

<details>
<summary>Models: repository, revision, file and SHA-256</summary>

- **Ministral 3 3B Instruct**, dense, architecture `mistral3`, from [`mistralai/Ministral-3-3B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16)
  - Repository: [`lmstudio-community/Ministral-3-3B-Instruct-2512-GGUF`](https://huggingface.co/lmstudio-community/Ministral-3-3B-Instruct-2512-GGUF/tree/94b49547f1931930f002226bc0a68b5f10a4ee25), revision `94b49547f1931930f002226bc0a68b5f10a4ee25`
  - File: `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`, 2,146,498,240 bytes (2.0 GiB)
  - SHA-256: `ee46f8f2cc4acf15e89699563e23b4a3919dce2e9ce7c44b53778d6590318e96`
- **Gemma 4 31B**, dense, architecture `gemma4`, from [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it)
  - Repository: [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/c1ac76e99d5513b141e8adde7288b85c3f9c32ec), revision `c1ac76e99d5513b141e8adde7288b85c3f9c32ec`
  - File: `gemma-4-31B-it-Q4_K_M.gguf`, 18,323,733,440 bytes (17.1 GiB)
  - SHA-256: `38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84`
- **Qwen3 32B**, dense, architecture `qwen3`, from [`Qwen/Qwen3-32B`](https://huggingface.co/Qwen/Qwen3-32B)
  - Repository: [`Qwen/Qwen3-32B-GGUF`](https://huggingface.co/Qwen/Qwen3-32B-GGUF/tree/938a7432affaec9157f883a87164e2646ae17555), revision `938a7432affaec9157f883a87164e2646ae17555`
  - File: `Qwen3-32B-Q4_K_M.gguf`, 19,762,149,024 bytes (18.4 GiB)
  - SHA-256: `efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689`
- **Muse Glimmer 1.5 30B**, dense, architecture `muse-glimmer`, from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
  - Repository: [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a), revision `3fd47b689ebdc2e160b537717cae869a85e1811a`
  - File: `Muse-Glimmer-1.5-30B-BF16.gguf`, 55,725,521,120 bytes (51.9 GiB)
  - SHA-256: `f370c4c7b51cf69b9e53070555a724067efb1e11ac64b324cc17e802dd953e87`
- **Gemma 4 26B A4B**, mixture of experts, architecture `gemma4`, from [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)
  - Repository: [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/tree/c099eb48e663fd284577b04978a94ffccb261841), revision `c099eb48e663fd284577b04978a94ffccb261841`
  - File: `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`, 16,947,541,728 bytes (15.8 GiB)
  - SHA-256: `f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f`
- **Qwen3 30B A3B**, mixture of experts, architecture `qwen3moe`, from [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B)
  - Repository: [`Qwen/Qwen3-30B-A3B-GGUF`](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/tree/e4d4bafdfb96a411a163846265362aceb0b9c63a), revision `e4d4bafdfb96a411a163846265362aceb0b9c63a`
  - File: `Qwen3-30B-A3B-Q4_K_M.gguf`, 18,556,685,824 bytes (17.3 GiB)
  - SHA-256: `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`
- **Qwen4 35B A3B**, mixture of experts, architecture `qwen4exp`, from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  - Repository: [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/tree/beca70cfdea28322e3ed11e224848936fb0ccfc6), revision `beca70cfdea28322e3ed11e224848936fb0ccfc6`
  - File: `Qwen4-35B-A3B-Q6_K.gguf`, 53,339,214,112 bytes (49.7 GiB)
  - SHA-256: `2b424fdbea8fdc8ca74bd3ebf5b2558c987c33fb083607d331eb07c795fc784d`
- **GLM-4.5-Air**, mixture of experts, architecture `glm4moe`, from [`zai-org/GLM-4.5-Air`](https://huggingface.co/zai-org/GLM-4.5-Air)
  - Repository: [`unsloth/GLM-4.5-Air-GGUF`](https://huggingface.co/unsloth/GLM-4.5-Air-GGUF/tree/506d64aa8c5cfe9dbbf00bc7a15739438f83204d), revision `506d64aa8c5cfe9dbbf00bc7a15739438f83204d`
  - Files, 72,975,748,384 bytes together (68.0 GiB):
    - `Q4_K_M/GLM-4.5-Air-Q4_K_M-00001-of-00002.gguf`, 50,000,746,752 bytes, SHA-256 `3e7e5d25a6db33b7c90f8c5203d6f490d6c0a4f04a46f228af0e33727db5df5e`
    - `Q4_K_M/GLM-4.5-Air-Q4_K_M-00002-of-00002.gguf`, 22,975,001,632 bytes, SHA-256 `ac6e50523d45c53faf3bf72d8fe109f3dd54bc6abe98a7773a3636112ead82a6`

The license is MIT for GLM-4.5-Air and Apache-2.0 for the others. About 20 GiB of the Qwen4 file is a table of n-gram embeddings that Libellula reads by row, so its size overstates the weights a token needs.

</details>

<details>
<summary>Raw data</summary>

The charts are drawn from these files. One row per run, warm-up included, as `--csv` prints it, after columns that identify the run: `axis`, `value`, `round`, `commit` and `swap_used_mib_before`, and in the comparison `model`.

- [Comparison](https://github.com/lucas-puerari/libellula/blob/main/docs/benchmarks/common.csv)
- [Other engines](https://github.com/lucas-puerari/libellula/blob/main/docs/benchmarks/engines.csv), with its own columns
- [Muse Glimmer 1.5 30B, BF16](https://github.com/lucas-puerari/libellula/blob/main/docs/benchmarks/muse-glimmer-1.5-30b-bf16.csv)
- [Qwen4 35B A3B, Q6_K](https://github.com/lucas-puerari/libellula/blob/main/docs/benchmarks/qwen4-35b-a3b-q6_k.csv)

</details>
