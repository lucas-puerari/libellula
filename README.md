<p align="center"><img src="docs/assets/logo.png" alt="Libellula logo: a geometric dragonfly" width="200"></p>

# Libellula

Libellula is a CPU inference engine for GGUF, safetensors (Hugging Face and MLX) and ONNX language models, written in Rust. It runs dense and mixture-of-experts (MoE) models within a fixed memory budget: weights that do not fit stay in the file and are read again when needed, so a model can be larger than RAM.

It generates a greedy completion of one prompt. It has no chat templates, sampling or server, and GPU backends are not implemented.

## Build

Install Rust with rustup (the toolchain is pinned in `rust-toolchain.toml`), then:

```sh
cargo build --release --locked --bin libellula
target/release/libellula generate path/to/model.gguf \
  --prompt "The chemical symbol for gold is" --max-tokens 8 --threads 8 --q8 \
  --memory 1GiB --cache 512MiB --text-only
```

Libellula does not download models: pass any file or directory in a [supported format](#usage). Without `--text-only` it also prints IDs, logits and timings. The [dense](#dense-models) and [mixture-of-experts](#mixture-of-experts) sections below explain how to size the budget for each kind of model. `make package-beta` builds a release archive in `target/dist` with the binary, these docs and dependency notices; inside it, run `./libellula` instead of `target/release/libellula`.

## Usage

```text
libellula generate <model> (--prompt TEXT [--text-only] | --ids ID,ID,...) [options]
libellula benchmark inference <model> (--prompt TEXT | --ids ID,ID,...) [options] [--csv]
libellula inspect <model.gguf>
libellula inspect hardware
```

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

A model is a GGUF file (for a split one, its first part), a safetensors directory as published on Hugging Face or by MLX (`config.json`, `tokenizer.json` and `model.safetensors`, or shards listed in `model.safetensors.index.json`) or an ONNX Runtime GenAI directory (`config.json`, `tokenizer.json` and `model.onnx`, with inline or external data). The ONNX Runtime GenAI builder does not write `config.json`: copy it from the source model.

| Format | Dense | Mixture of experts | Weights |
|---|---|---|---|
| GGUF | `gemma4`, `llama`, `mistral3`, `muse-glimmer`, `qwen2`, `qwen3` | `gemma4`, `glm4moe`, `qwen3moe`, `qwen4exp` | F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| Safetensors | `qwen2`, `qwen3` | `qwen3_moe` | F32, F16, BF16 |
| MLX safetensors | `qwen2`, `qwen3` | `qwen3_moe` | 4- or 8-bit affine |
| ONNX | `qwen2`, `qwen3` | `qwen3_moe` (`QMoE`) | 4- or 8-bit `MatMulNBits` and `QMoE`, with or without zero points; F32, F16 or BF16 embedding |

Only Q4_K and Q6_K weights have quantized activations; every other format uses F32 activations, so `--q8` runs it like `--pool`. Quantized safetensors other than MLX (GPTQ, AWQ, FP8) are not supported.

## Dense models

A dense model uses every weight matrix for every token, so whatever `--cache` does not hold is read from the file once per generated token (and once per prompt batch). Decode speed falls with the uncached share, down to the speed of the storage when little is cached. The defaults are `--cache-policy pinned` and `--prefill-batch 1`; raise the batch for long prompts.

## Mixture of experts

A MoE layer uses only a few experts per token, and each expert matrix is cached on its own, so RAM holds the experts a prompt actually uses and the rest are read on demand. For models with experts the defaults become `--cache-policy adaptive` and `--prefill-batch 512`. In both cases choose `--memory` so the rest of the system keeps enough memory.

## Performance

On an Apple M4 Pro with 24 GB of RAM, `--memory 8GiB` and 8 threads. Medians of three runs with a prompt of 23 to 27 tokens:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmarks/decode-dark.svg">
  <img src="docs/benchmarks/decode-light.svg" alt="Decode speed of eight models with an 8 GiB memory budget, on a logarithmic scale; the table below has the values" width="760">
</picture>

| Model | Kind | File | First token | Decode | Peak RSS |
|---|---|---|---|---|---|
| Ministral 3 3B Instruct Q4_K_M | dense | 2.0 GiB | 0.3 s | 73.8 tokens/s | 2.1 GiB |
| Gemma 4 31B Q4_K_M | dense | 17.1 GiB | 8.6 s | 0.24 tokens/s | 7.9 GiB |
| Qwen3 32B Q4_K_M | dense | 18.4 GiB | 7.9 s | 0.28 tokens/s | 7.3 GiB |
| Muse Glimmer 1.5 30B BF16 | dense | 51.9 GiB | 50.9 s | 0.061 tokens/s | 6.4 GiB |
| Gemma 4 26B A4B Q4_K_M | mixture of experts | 15.8 GiB | 3.8 s | 6.89 tokens/s | 7.0 GiB |
| Qwen3 30B A3B Q4_K_M | mixture of experts | 17.3 GiB | 2.6 s | 12.4 tokens/s | 7.0 GiB |
| Qwen4 35B A3B Q6_K | mixture of experts | 49.7 GiB | 4.0 s | 6.49 tokens/s | 6.9 GiB |
| GLM-4.5-Air Q4_K_M | mixture of experts | 68.0 GiB | 15.8 s | 0.70 tokens/s | 7.3 GiB |

[Benchmarks](docs/benchmarks.md) shows how memory, cache policy, threads, reads and prefill batch change these numbers, with the exact files (revision and SHA-256), commands and raw data.

## Development

```sh
make setup    # needs Lefthook 2 (brew install lefthook); installs cargo-llvm-cov and the Git hooks
make check    # format, Clippy, tests and 100% line and function coverage
make help     # every other target: fuzzing, Metal checks, packaging
```

Commits follow Conventional Commits, and the Git hooks refuse direct commits to `main`. CI runs `make check` and a packaging smoke test on macOS and Linux, the tests on Windows, the i8mm kernels on an emulated Arm CPU and `cargo deny`, and fuzzes the GGUF, safetensors and ONNX parsers. See [architecture](docs/architecture.md) for the design and its limits, [contributing](CONTRIBUTING.md) before opening a pull request and the [security policy](SECURITY.md) to report a vulnerability.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE).
