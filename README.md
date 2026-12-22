<p align="center"><img src="docs/assets/logo.png" alt="Libellula logo: a geometric dragonfly" width="200"></p>

# Libellula

Libellula is a CPU inference engine for GGUF, safetensors (Hugging Face and MLX) and ONNX language models, written in Rust. It runs dense and mixture-of-experts (MoE) models within a fixed memory budget: weights that do not fit stay in the file and are read again when needed, so a model can be larger than RAM.

It generates a greedy completion of one prompt. It has no chat templates, sampling or server, and GPU backends are not implemented.

## Build

Install Rust with rustup (the toolchain is pinned in `rust-toolchain.toml`), then:

```sh
cargo build --release --locked --bin libellula
./scripts/fetch-qwen.sh            # Qwen3-0.6B Q4_K_M, 397 MB, pinned by SHA-256
target/release/libellula generate .local/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "The chemical symbol for gold is" --max-tokens 8 --threads 8 --q8 \
  --memory 1GiB --cache 512MiB --text-only
```

The completion starts with ` Au.`. Without `--text-only` Libellula also prints IDs, logits and timings. The [dense](#dense-models) and [mixture-of-experts](#mixture-of-experts) sections below show each kind of model at a budget smaller than its file. `make package-beta` builds a release archive in `target/dist` with the binary, these docs, the download script and dependency notices; inside it, run `./libellula` instead of `target/release/libellula`.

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

A model is a GGUF file, a safetensors directory as published on Hugging Face or by MLX (`config.json`, `tokenizer.json` and `model.safetensors`, or shards listed in `model.safetensors.index.json`) or an ONNX Runtime GenAI directory (`config.json`, `tokenizer.json` and `model.onnx`, with inline or external data). The ONNX Runtime GenAI builder does not write `config.json`: copy it from the source model. The builder has no Qwen3 MoE class; `scripts/export-onnx-qwen3moe.py` adds one on top of its generic `QMoE` export.

| Format | Dense | Mixture of experts | Weights |
|---|---|---|---|
| GGUF | `llama`, `mistral3`, `qwen2`, `qwen3` | `qwen3moe` | F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K |
| Safetensors | `qwen2`, `qwen3` | `qwen3_moe` | F32, F16, BF16 |
| MLX safetensors | `qwen2`, `qwen3` | `qwen3_moe` | 4- or 8-bit affine |
| ONNX | `qwen2`, `qwen3` | `qwen3_moe` (`QMoE`) | 4- or 8-bit `MatMulNBits` and `QMoE`, with or without zero points; F32, F16 or BF16 embedding |

Only Q4_K and Q6_K weights have quantized activations; every other format uses F32 activations, so `--q8` runs it like `--pool`. Quantized safetensors other than MLX (GPTQ, AWQ, FP8) are not supported.

## Dense models

```sh
./scripts/fetch-qwen.sh            # as above
target/release/libellula generate .local/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "The chemical symbol for gold is" --max-tokens 8 --threads 8 --q8 \
  --memory 192MiB --cache 128MiB --text-only
```

A dense model uses every weight matrix for every token, so whatever `--cache` does not hold is read from the file once per generated token (and once per prompt batch). Decode speed falls with the uncached share: Ministral 3 3B runs at 50 tokens per second fully cached and at 5.7 with a 256 MiB budget. The defaults are `--cache-policy pinned` and `--prefill-batch 1`; raise the batch for long prompts.

## Mixture of experts

```sh
./scripts/fetch-qwen.sh 30B-A3B    # 17.3 GiB
target/release/libellula generate .local/models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
  --prompt "The chemical symbol for gold is" --max-tokens 16 --threads 8 --q8 \
  --memory 8GiB --cache 6400MiB --text-only
```

A MoE layer uses only a few experts per token, and each expert matrix is cached on its own, so RAM holds the experts a prompt actually uses and the rest are read on demand. For models with experts the defaults become `--cache-policy lfu` and `--prefill-batch 512`. In both cases choose `--memory` so the rest of the system keeps enough memory.

## Performance

Tokens per second on an Apple M4 Pro with 24 GB and 8 threads. See [benchmarks](docs/benchmarks.md) for prefill, memory, method and raw data.

| Kind | Workload | Libellula | llama.cpp | Colibri |
|---|---|---:|---:|---:|
| Dense | Qwen3-0.6B, decode after a short prompt | 169 to 196 | 217 to 225 | 51 to 52 |
| Dense | Qwen3-0.6B, prefill of a 601-token prompt | 392 | 925 | 186 |
| Dense | Ministral 3 3B, decode, cached / 256 MiB budget | 50 / 5.7 | 73 | not supported |
| MoE | Qwen3-30B-A3B, decode, 7.6 GiB peak RSS | 11.3 to 17.1 | no token in 20 min | 8.6 to 10.4 |

## Development

```sh
make setup    # needs Lefthook 2 (brew install lefthook); installs cargo-llvm-cov and the Git hooks
make check    # format, Clippy, tests and 100% line and function coverage
make help     # every other target: validation against reference outputs, benchmarks, packaging
```

Commits follow Conventional Commits, and the Git hooks refuse direct commits to `main`. CI runs `make check` and a packaging smoke test on macOS and Linux, the tests on Windows, the i8mm kernels on an emulated Arm CPU and `cargo deny`, and fuzzes the GGUF, safetensors and ONNX parsers. See [architecture](docs/architecture.md) for the design and its limits, [contributing](CONTRIBUTING.md) before opening a pull request and the [security policy](SECURITY.md) to report a vulnerability.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE).
