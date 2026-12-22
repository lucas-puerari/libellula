<p align="center"><img src="docs/assets/logo.png" alt="Libellula logo: a geometric dragonfly" width="200"></p>

# Libellula

Run language models larger than your RAM, on the CPU. You set a memory budget; the weights that do not fit stay in the file and are read when needed.

Libellula is written in Rust and runs dense and mixture-of-experts (MoE) models from GGUF, safetensors (Hugging Face and MLX) and ONNX files. It generates a greedy completion of one prompt: there are no chat templates, sampling, server or GPU backends.

**Mixture-of-experts models** can be much larger than RAM, because each token uses a few experts:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmarks/moe-dark.svg">
  <img src="docs/benchmarks/moe-light.svg" alt="File size and decode speed of four mixture-of-experts models with an 8 GiB memory budget; the table below has the values" width="820">
</picture>

<details>
<summary>Exact values</summary>

| Model | File | First token | Decode | Peak RSS |
|---|---|---|---|---|
| Gemma 4 26B A4B Q4_K_M | 15.8 GiB | 3.8 s | 6.89 tokens/s | 7.0 GiB |
| Qwen3 30B A3B Q4_K_M | 17.3 GiB | 2.6 s | 12.4 tokens/s | 7.0 GiB |
| Qwen4 35B A3B Q6_K | 49.7 GiB | 4.0 s | 6.49 tokens/s | 6.9 GiB |
| GLM-4.5-Air Q4_K_M | 68.0 GiB | 15.8 s | 0.70 tokens/s | 7.3 GiB |

</details>

**Dense models** use every weight for every token, so they are fast when they fit in the budget:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmarks/dense-dark.svg">
  <img src="docs/benchmarks/dense-light.svg" alt="File size and decode speed of four dense models with an 8 GiB memory budget; the table below has the values" width="820">
</picture>

<details>
<summary>Exact values</summary>

| Model | File | First token | Decode | Peak RSS |
|---|---|---|---|---|
| Ministral 3 3B Instruct Q4_K_M | 2.0 GiB | 0.3 s | 73.8 tokens/s | 2.1 GiB |
| Gemma 4 31B Q4_K_M | 17.1 GiB | 8.6 s | 0.24 tokens/s | 7.9 GiB |
| Qwen3 32B Q4_K_M | 18.4 GiB | 7.9 s | 0.28 tokens/s | 7.3 GiB |
| Muse Glimmer 1.5 30B BF16 | 51.9 GiB | 50.9 s | 0.061 tokens/s | 6.4 GiB |

</details>

Both with `--memory 8GiB` and 8 threads, medians of three runs. See [benchmarks](docs/benchmarks.md) for what each option changes, a comparison with llama.cpp and Colibrì, and how to reproduce the numbers.

## Quick start

Install Rust with rustup, then build and run a model you already have (Libellula does not download any):

```sh
cargo build --release --locked --bin libellula
target/release/libellula generate path/to/model.gguf \
  --prompt "The chemical symbol for gold is" --max-tokens 8 --threads 8 --q8 \
  --memory 1GiB --cache 512MiB --text-only
```

Without `--text-only` it also prints IDs, logits and timings.

## Choose the budget

`--memory` is the whole budget and `--cache` the part of it that keeps weights in RAM. Leave enough memory for the rest of the system.

- **Dense:** every token uses every weight, so what `--cache` does not hold is read again for each token. Speed falls to that of the storage when little is cached. For long prompts raise `--prefill-batch`.
- **Mixture of experts:** every token uses a few experts, and each is cached on its own. A cache much smaller than the file can hold the ones a prompt uses. The defaults become `--cache-policy adaptive` and `--prefill-batch 512`.

## Usage

```text
libellula generate <model> (--prompt TEXT [--text-only] | --ids ID,ID,...) [options]
libellula benchmark inference <model> (--prompt TEXT | --ids ID,ID,...) [options] [--csv]
libellula inspect <model.gguf>
libellula inspect hardware
```

<details>
<summary>Options</summary>

| Option | Default | Meaning |
|---|---|---|
| `--max-tokens N` | 8 | Tokens to generate. Stops earlier at end of sequence. |
| `--memory SIZE` | 16MiB | Tensor budget: KV cache, activations, weight cache and streamed blocks. |
| `--cache SIZE` | 0 | Part of `--memory` that keeps whole weight matrices resident. |
| `--cache-policy` | `pinned` | `pinned`, `lru`, `lfu` or `adaptive`. |
| `--threads N` | 1 | Compute threads, 1 to 64. |
| `--q8` | off | Quantize activations for Q4_K and Q6_K weights. Fastest path. `--pool` keeps F32 activations. |
| `--prefill-batch N` | 1 | Prompt positions per pass, 1 to 512. Larger values read each weight once for more positions. |
| `--prefetch`, `--adaptive` | sequential | Read the next weight block during compute, or choose by measurement. |

Sizes accept bytes or a B, KiB, MiB or GiB suffix. `benchmark inference` reports time to first token, prefill and decode rates, bytes read, cache hits and peak RSS.

</details>

<details>
<summary>Supported models and formats</summary>

| Format | Dense | Mixture of experts | Weights |
|---|---|---|---|
| GGUF | `gemma4`, `llama`, `mistral3`, `muse-glimmer`, `qwen2`, `qwen3` | `gemma4`, `glm4moe`, `qwen3moe`, `qwen4exp` | F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| Safetensors | `qwen2`, `qwen3` | `qwen3_moe` | F32, F16, BF16 |
| MLX safetensors | `qwen2`, `qwen3` | `qwen3_moe` | 4- or 8-bit affine |
| ONNX | `qwen2`, `qwen3` | `qwen3_moe` (`QMoE`) | 4- or 8-bit `MatMulNBits` and `QMoE`, with or without zero points; F32, F16 or BF16 embedding |

A model is a GGUF file (for a split one, its first part), a safetensors directory as published on Hugging Face or by MLX (`config.json`, `tokenizer.json` and `model.safetensors`, or shards listed in `model.safetensors.index.json`) or an ONNX Runtime GenAI directory (`config.json`, `tokenizer.json` and `model.onnx`, with inline or external data). The ONNX Runtime GenAI builder does not write `config.json`: copy it from the source model.

Only Q4_K and Q6_K weights have quantized activations; every other format uses F32 activations, so `--q8` runs it like `--pool`. Quantized safetensors other than MLX (GPTQ, AWQ, FP8) are not supported.

</details>

## Development

```sh
make setup    # needs Lefthook 2 (brew install lefthook); installs cargo-llvm-cov and the Git hooks
make check    # format, Clippy, tests and 100% line and function coverage
make help     # every other target: fuzzing, Metal checks, packaging
```

- [Architecture](docs/architecture.md): the design and its limits
- [Contributing](CONTRIBUTING.md): read it before opening a pull request
- [Security policy](SECURITY.md): how to report a vulnerability

`make package-beta` builds a release archive in `target/dist` with the binary, these docs and dependency notices; inside it, run `./libellula` instead of `target/release/libellula`.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE).
