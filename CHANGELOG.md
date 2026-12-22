# Changelog

All notable changes to Libellula are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

First release: a CPU inference engine that generates a greedy completion of one prompt, for dense and mixture-of-experts models, within a fixed memory budget.

### Added

- **Model formats.** GGUF files, whole or split; safetensors directories as published on Hugging Face (F32, F16, BF16) or by MLX (4- or 8-bit affine), single-file or sharded; ONNX Runtime GenAI directories (4- or 8-bit `MatMulNBits` and `QMoE`, with or without zero points, inline or external data). GGUF weights may be F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K or Q6_K.
- **Dense and mixture-of-experts models.** `qwen2`, `qwen3` and Qwen3 MoE in every format; `llama`, `mistral3`, `muse-glimmer`, Gemma 4 (`gemma4`, dense and MoE, without the variants that share KV layers), GLM-4.5 MoE (`glm4moe`) and Qwen4 MoE (`qwen4exp`, up to 2,048 positions for Qwen4-35B-A3B) from GGUF.
- **A fixed memory budget.** `--memory` bounds the KV cache, activations, weight cache and streamed weight blocks. Weights that do not fit stay in the file and are read again when needed, so a model can be larger than RAM.
- **Weight cache.** `--cache` keeps whole matrices resident under the `pinned`, `lru`, `lfu` or `adaptive` policy. Each expert matrix is cached on its own, so RAM holds the experts a prompt uses. Models with experts, in any format, default to `adaptive` and a prefill batch of 512. Experts that are not cached are read concurrently, in decode while the cached ones are computed.
- **CPU execution.** `--q8` quantizes activations for Q4_K and Q6_K weights, with Arm NEON dot-product kernels and, on CPUs with i8mm, SMMLA row pairs during prefill, or with AVX2 kernels on x86-64, chosen at run time; `--pool` keeps F32 activations. `--prefill-batch` reads each weight once for up to 512 prompt positions. `--prefetch` and `--adaptive` overlap weight reads with compute.
- **Commands.** `generate`; `benchmark inference` (time to first token, prefill and decode rates, bytes read, cache hits, peak RSS, optional CSV); `benchmark matvec` and `benchmark memory`; `inspect` for a GGUF file or the hardware.
- **Checks on load.** An ONNX graph whose nodes are not connected the way the decoder computes them is refused instead of producing wrong text.
- **Release archives** for Linux x86_64 and aarch64 (glibc 2.35 or later; the aarch64 build runs on any 64-bit Arm CPU and uses the dot-product and i8mm kernels where the CPU has them), macOS arm64 and Windows x86_64. Each holds the binary, the documentation, the license texts of every dependency and a SHA-256 checksum.

Tests build synthetic models in code and depend on no published checkpoint; [architecture](https://github.com/lucas-puerari/libellula/blob/main/docs/architecture.md#validation) lists what they check. Libellula downloads nothing: models are files you provide. [Benchmarks](https://github.com/lucas-puerari/libellula/blob/main/docs/benchmarks.md) compares eight dense and mixture-of-experts models, with exact files and commands.

Known limitations: no sampling, chat templates or server; no GPU backend; quantized safetensors other than MLX (GPTQ, AWQ, FP8) and unquantized ONNX models do not load. The macOS binary is not signed or notarized, so Gatekeeper blocks it when a browser downloaded the archive: `xattr -d com.apple.quarantine libellula` clears the flag.

[0.1.0]: https://github.com/lucas-puerari/libellula/releases/tag/v0.1.0
