# Benchmarks

Apple M4 Pro (12 cores, 24 GB), macOS 15.5, 8 compute threads per engine, December 2026. Each run is a fresh process, and engines alternate within each round. Other applications kept about 15 GB of swap in use. Raw samples: [Qwen3-0.6B](benchmarks/m4-pro-qwen3-0.6b.csv), [Ministral 3 3B](benchmarks/m4-pro-ministral-3b.csv), [Qwen3-30B-A3B](benchmarks/m4-pro-qwen3-30b-a3b.csv).

## Dense: Qwen3-0.6B Q4_K_M

Median of six runs per workload. Prompts are plain text without a chat template.

| | Libellula | llama.cpp | Colibri |
|---|---:|---:|---:|
| Decode, 5 to 8-token prompts (tok/s) | 169 to 196 | 217 to 225 | 51 to 52 |
| First token, same prompts (ms) | 77 to 84 | 249 to 254 | 144 to 159 |
| Prefill, 601-token prompt (tok/s) | 392 | 925 | 186 |
| First token, 601-token prompt (s) | 1.59 | 0.90 | 3.33 |
| Decode after the 601-token prompt (tok/s) | 134 | 146 | 48 |
| Highest peak RSS, short / long prompt (MiB) | 427 / 831 | 868 / 1010 | 582 / 901 |
| Greedy IDs equal to llama.cpp's | 4 of 5 workloads | | 2 of 5 |

Ranges span the four short workloads. On the 32-token continuation of `The chemical symbol for gold is`, Libellula diverged from llama.cpp after 22 tokens and Colibri after 5. Colibri also diverged after 5 tokens on the 8-token run and from the first token on `La capitale italiana è`.

llama.cpp prefills long prompts 2.4 times faster than Libellula. About 30% of Libellula's prefill time is spent outside the matrix kernels (attention, synchronization, writing results), so faster kernels alone will not close the gap.

## Dense: Ministral 3 3B Instruct 2512 Q4_K_M

Median of six runs, prompt `The chemical symbol for gold is` (7 IDs). Colibri 2.4.0 does not support the `mistral3` architecture.

| | Libellula, weights cached | Libellula, 256 MiB budget | llama.cpp |
|---|---:|---:|---:|
| Decode, 20 / 32 tokens (tok/s) | 50.2 / 50.3 | 5.7 (20 only) | 73.3 / 72.8 |
| First token (ms) | 236 | 314 | 1044 |
| Peak RSS (MiB) | 2103 | 456 | 4194 |
| Greedy IDs equal to llama.cpp's | 20 / 20, 32 / 32 | 20 / 20 | |

With a 256 MiB budget Libellula rereads most weights from the file for every token. llama.cpp's RSS counts the memory-mapped file and its repacked copy of the weights, and its first token includes the repacking.

## Mixture of experts: Qwen3-30B-A3B-Instruct-2507 Q4_K_M

The file is 17.3 GiB, so no engine can keep it in RAM next to the other applications. Both engines were limited to about 7.6 GiB peak RSS and read the remaining experts from the SSD. Prompts use the model's chat template. Median of two rounds.

| Request | Prompt IDs | Libellula decode | Colibri decode | Libellula first token (s) | Colibri first token (s) | Common greedy prefix |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 28 | 17.13 | 10.39 | 2.98 | 3.14 | 37 / 128 |
| Rotating 1 | 31 | 14.15 | 9.17 | 2.69 | 3.44 | 122 / 128 |
| Rotating 2 | 32 | 11.28 | 8.59 | 2.76 | 3.29 | 3 / 128 |
| Rotating 3 | 36 | 12.85 | 9.43 | 3.09 | 3.65 | 118 / 128 |
| Rotating 4 | 42 | 13.00 | 9.28 | 3.03 | 3.63 | 23 / 128 |
| Long | 512 | 6.30 | 6.04 | 12.85 | 18.52 | 16 / 16 |

Decode is in tokens per second. Peak RSS was 7.56 GiB for Libellula and 7.67 GiB for Colibri. llama.cpp produced no token within 20 minutes while its RSS grew to 12 GiB.

Greedy outputs diverge because small numeric differences change one token and every later input. To check the arithmetic, llama.cpp ran a copy of the model truncated to its first four layers: the top five first-token logits matched Libellula's `--q8` output to about 1e-5.

## Method

- Libellula: `benchmark inference --q8 --csv`. Qwen3-0.6B: `--memory 1GiB --cache 512MiB --prefill-batch 512`. Ministral: `--memory 2304MiB --cache 2112MiB`, or `--memory 256MiB --cache 192MiB` for the small budget. MoE: `--cache 6400MiB --memory 7424MiB --cache-policy lfu --prefill-batch 512`.
- llama.cpp: built from source for `armv8.6-a+dotprod+i8mm+fp16` with Metal and BLAS off, called through [`llama-cpu.cpp`](../scripts/llama-cpu.cpp) with its default weight repacking and flash attention, F32 KV cache and memory-mapped weights.
- Colibri 2.4.0, `qwen36` engine, through [`colibri-cpu.py`](../scripts/colibri-cpu.py). For the MoE model it kept 52 expert slots per layer (about 2.9 MiB each), chosen to match Libellula's peak RSS.
- Times run from model setup to the first generated ID inside the process, except Colibri's first token, which includes process launch. Decode excludes the first generated token.
- The harness checks that every engine receives identical prompt IDs and that each engine's output repeats across runs.

## Reproduce

```sh
# llama.cpp helper, with LLAMA pointing at a llama.cpp checkout
cmake -S "$LLAMA" -B "$LLAMA/build-cpu" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16
cmake --build "$LLAMA/build-cpu" -j
c++ -O3 -std=c++17 scripts/llama-cpu.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  -L"$LLAMA/build-cpu/bin" -Wl,-rpath,"$LLAMA/build-cpu/bin" -lllama -o target/llama-upstream

# Colibri, installed under .local
.local/bin/coli import .local/models/Qwen3-0.6B-Q4_K_M.gguf --mode link --out target/colibri-beta/qwen
.local/bin/coli import .local/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf --mode link \
  --out target/colibri-beta/qwen3-30b-a3b

cargo build --release --locked --bin libellula
python3 scripts/benchmark-beta.py --model .local/models/Qwen3-0.6B-Q4_K_M.gguf --runs 6
python3 scripts/benchmark-beta.py --suite ministral --model /path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --runs 6
python3 scripts/benchmark-datapoint.py \
  .local/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf=target/colibri-beta/qwen3-30b-a3b \
  --engines libellula,colibri --cache 6400 --cache-policy lfu --prefill-batch 512 \
  --colibri-cap 52 --tokenizer .local/models/Qwen3-0.6B-Q4_K_M.gguf --rounds 2
```

Both scripts write CSV files to `target/benchmarks`.
