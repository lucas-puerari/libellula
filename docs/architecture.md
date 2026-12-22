# Architecture

Libellula runs a GGUF, safetensors or ONNX decoder on the CPU under a fixed tensor budget. Weights that do not fit stay in the file and are read again when needed, so a model can be larger than RAM.

## Crates

| Path | Role |
|---|---|
| `crates/core` | Matrix shapes and block plans derived from a byte budget. No I/O. |
| `crates/gguf` | GGUF v3 index and metadata reader with bounded tensor readers. |
| `crates/inference` | The generation loop and tokenizer; `format/` loads GGUF, safetensors and ONNX models; `decoder/` holds the hyperparameters, the layer and its numerics (norms, rope, attention with the KV cache, SwiGLU and routing); `weights/` holds the weight source, the weight cache and the projections that read through them. |
| `crates/cpu` | Matrix-vector and prompt-batch kernels, the worker pool and I/O scheduling; `quant/` holds the row kernels of each weight format (float, affine, GGML legacy and K-quants), `q8/` the Q8_K activation kernels with their NEON and i8mm versions. |
| `backends/metal` | Experimental Metal matrix-vector benchmark. Not used for inference. |
| `crates/bench`, `crates/cli` | Timing helpers and the `libellula` command. |

## Models

- Architectures: dense `llama`, `mistral3`, `qwen2` and `qwen3`, and mixture-of-experts `qwen3moe`. They share attention and differ only in the feed-forward block (see below). Qwen2 adds Q, K and V biases. Qwen3 normalizes each query and key head. Qwen models rotate split halves of each head and the others rotate adjacent pairs.
- Weight formats: F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K, chosen per tensor, and affine weights (4 or 8 bits, groups of 32, 64 or 128, BF16, F16 or F32 scales, with MLX biases, ONNX zero points or, for symmetric ONNX codes, the middle code as zero point). Embeddings are decoded one row at a time. A missing output matrix reuses the embedding.
- Safetensors (Hugging Face or MLX) and ONNX directories are translated on load into the GGUF tensor names and metadata keys, so the decoder does not depend on the format. Safetensors and ONNX map `qwen2`, `qwen3` and `qwen3_moe`; HF weights rotate split halves. A matrix with MLX scales and biases is affine; any other matrix is read in its stored F32, F16 or BF16. A `quantization_config` without MLX's `quantization` (GPTQ, AWQ, FP8) is rejected.
- Shard and external data file names come from the model, so Libellula accepts only plain file names inside the model directory.
- ONNX graphs are not interpreted. Libellula reads the `MatMulNBits` and `GatherBlockQuantized` weights, the attention biases of `Add` nodes and the norms, and rejects graphs with other operators or with attention settings that differ from `config.json`. A matrix's role comes from its node name (`/model/layers.0/attn/q_proj/...`), which onnx-community exports and the ONNX Runtime GenAI builder both derive from the module path, and the graph's edges must connect those roles as the decoder does: each projection reads its layer's norm, q, k and v reach attention in that order through their own norms (or packed, without norms), the output projection reads its layer's attention, SiLU applies to the gate and not the up product, and experts follow their layer's router. Reshapes, casts and biases between them are allowed; residuals and the rest of the graph are not traced. Fused `qkv_proj` and `gate_up_proj` matrices and their biases are split by rows into the separate GGUF tensors. The embedding and head may share codes in either direction, and an unquantized embedding is a plain `Gather`. A `QMoE` node holds a layer's experts: symmetric codes on the `MatMulNBits` grid, fused gate and up rows interleaved (gate, up, gate, up), which Libellula reads as two matrices taking every other row, zero or no biases, SwiGLU, and softmax top-k routing renormalized as Qwen3 does; its router is a `MatMulNBits` named `moe/router`. Other activations, routing, zero points and non-zero biases are rejected. The rotary base comes from the graph's cos and sin tables, which ONNX Runtime applies: in the pinned Qwen3-0.6B export they use 10000 although `config.json` says 1000000.
- The tokenizer reads the vocabulary from the GGUF file or `tokenizer.json` (Tekken or Qwen2 BPE) and does plain completion without a chat template. Generation is greedy: the largest logit wins and ties go to the lowest ID.

## Memory budget

`--memory` covers the KV cache for the whole request, activations for the prompt batch, norm weights, the weight cache (`--cache`) and at least one streamed weight block. Libellula reserves all of these before the first forward pass and fails early if a weight row does not fit. Tokenizer tables, metadata, thread stacks, allocator overhead and the OS page cache are outside the budget, so process RSS is higher.

## Weights

Each projection is a contiguous byte range of the file. Sharded safetensors and ONNX external data are laid end to end in one offset space, so several files read like one. MLX and ONNX store a quantized matrix as two or three tensors (codes, scales, and biases or zero points unless the codes are symmetric); Libellula gives it a virtual range past the end of the last file and assembles each row from the three tensors when it is read, so caching and streaming work the same without converting the model. The weight cache keeps whole packed matrices, keyed by file offset, up to `--cache` bytes and 131,072 entries.

| Policy | When the cache is full |
|---|---|
| `pinned` (default) | Keep what is resident and stream the rest. Loads every matrix that fits before the first token. |
| `lru` | Evict the least recently used matrices. |
| `lfu` | Evict the least frequently used matrices, oldest first on ties. |
| `adaptive` | Admit a matrix only if it was used more often than every matrix it would evict, over the last 4,096 accesses. |

A matrix the cache rejects is streamed in row blocks through its own I/O scheduler. Sequential reads are the default. `--prefetch` reads the next block while the current one is computed, and `--adaptive` chooses between the two from measured timings. Prefetch only helped large projections at mid-size budgets in our tests, so it is off by default.

## Execution

- **Scoped workers (default):** each projection splits its rows across up to `--threads` threads with F32 activations.
- **Pool (`--pool`, `--q8`):** workers persist for the whole request and take rows from a shared cursor. Projections that share an input (Q, K and V; gate and up) run as one job once they are cached.
- **Q8 activations (`--q8`):** inputs to Q4_K and Q6_K matrices are quantized to Q8_K once per job, as in llama.cpp's CPU path, and multiplied with integer dot products. Greedy output can differ from F32 after many tokens.
- **Prompt batches (`--prefill-batch N`, up to 512):** each weight block is read once and applied to up to N prompt positions. On CPUs with i8mm (Apple M2 and later), Q8 batches multiply two rows by two positions with one SMMLA instruction. Libellula detects i8mm at run time. The SMMLA, dot-product and portable kernels return identical bits, and a test compares them.
- **Attention:** keys and values are F32. Each KV head's history is split into chunks of 64 keys whose partial softmax results merge in key order, so output does not depend on the thread count.

The workspace denies `unsafe`. The exceptions are `crates/cpu/src/q8/neon.rs` and `crates/cpu/src/q8/i8mm.rs`. Their unsafe code is limited to vector loads from fixed-size arrays, calls to `#[target_feature]` functions and one register-only `smmla` instruction written as inline assembly, because Rust has no stable intrinsic for it. Libellula detects dotprod and i8mm at run time, and each module hands out its kernels only after that check, so a CPU without them keeps the portable kernels.

## Feed-forward: dense and mixture of experts

The two kinds of model differ in how much of the file one token touches, which sets how the budget is spent.

### Dense

A dense layer computes `down(silu(gate(x)) * up(x))` with three matrices that every token uses. Gate and up share their input and run as one pool job once cached. Because every matrix is needed for every token, a matrix that is not cached is streamed once per token (or once per prompt batch), and decode speed is set by the uncached share of the weights. The defaults keep what fits resident (`pinned`) and use a prompt batch of 1; `--prefill-batch` divides the rereads of a long prompt.

### Mixture of experts

A `qwen3moe` layer replaces the dense block with a router and `expert_count` experts, following llama.cpp's `build_moe_ffn`:

1. The router scores every expert for each position. A softmax gives probabilities.
2. The `expert_used_count` most probable experts are selected, ties going to the lower index, and their probabilities are renormalized to sum to one.
3. The output is the weighted sum of `down(silu(gate(x)) * up(x))` over the selected experts.

GGUF and MLX store each layer's experts as three 3D tensors; Hugging Face stores every expert matrix apart, and Libellula reads them as one 3D tensor through a virtual concatenation; ONNX holds them in a `QMoE` node, gate and up fused with their rows interleaved. A `qwen3_moe` config must route like this: `norm_topk_prob` true, every layer sparse. Libellula treats every expert matrix as its own cache entry. Qwen3-30B-A3B has 18,432 of them. A forward pass routes all positions of the prompt batch, groups positions by expert and runs each selected expert once on all its positions. Before computing, the cache admits all missing selected matrices under its policy and reads them in parallel. Matrices admitted together never evict each other.

Only a few experts run per token, so a cache much smaller than the file can hold the experts a prompt keeps using. Large prompt batches matter more than for dense models, because a long prompt reaches most experts in every batch. For a model with experts, in any format, Libellula therefore defaults to `lfu` and a prompt batch of 512 unless you set them.

## Validation

- Every production line and function in the workspace is covered by tests (`make check`).
- Dense: fixed llama.cpp references check tokenizer IDs, greedy IDs and logits on Qwen3-0.6B (`make validate-qwen`) and Ministral 3 3B (`make validate-generation`). The Ministral logits come from llama.cpp on an F32 copy of the weights and must match within 0.001. `make validate-low-bit` does the same for the Q2_K and Q3_K_M files of Qwen3-0.6B over 32 greedy IDs; the Q2_K and Q3_K row decoders also matched llama.cpp's dequantization bit for bit on a million random values each.
- Safetensors: `make validate-safetensors` checks Qwen3-0.6B and Qwen2.5-0.5B, both as published in BF16 and as MLX 4-bit (BF16 and F16 factors), against mlx-lm with F32 parameters: the same greedy IDs, logits within 0.001.
- ONNX: `make validate-onnx` checks the pinned onnx-community Qwen3-0.6B (mixed 4- and 8-bit, zero points) against ONNX Runtime GenAI with F32 activations, with the same tolerance. `make export-onnx` exports Qwen2.5-0.5B (4-bit, blocks of 32) and Qwen3-0.6B (8-bit, blocks of 64) with the builder versions in `scripts/onnx-builder-requirements.txt`, checking the hash of each export, and `make validate-onnx-builder` checks both the same way: symmetric codes, fused projections, attention biases and external data.
- ONNX mixture of experts: `make export-onnx-moe` exports the two-layer Qwen3-30B-A3B of `make fetch-moe-safetensors` with `QMoE` experts (4-bit, blocks of 32) and `make validate-onnx-moe` checks it the same way. Hugging Face had no official quantized ONNX export of a Qwen3 MoE in December 2026 (the ONNX Runtime team's tiny random one is unquantized, with float `MatMul` and `MoE` nodes, but names and routes its experts the same way), so `make validate-onnx-moe-export` checks the export against the model it came from: every router and expert weight must be the nearest code to the original, which a misplaced expert, a swapped gate and up row or a shifted router row would break. Streaming this export for 16 tokens with a 256 MiB cache from a freshly mounted disk image, the device read 690 MB, against 627 MB for MLX 4-bit: 1.10 times, like the bytes Libellula requested (4.27 GB and 3.85 GB), so interleaved gate and up rows were not read from the device twice. The page cache held the whole model, so this rests on an expert's gate and up being read one after the other, not on a run under memory pressure.
- Synthetic models: random safetensors (unquantized and MLX, single file and sharded) and ONNX models of 11 layers, so layer numbers reach two digits, must generate what their dequantized F32 GGUF copies generate.
- Mixture of experts: synthetic GGUF, Hugging Face, MLX and ONNX models check routing in every execution mode. On a four-layer copy of Qwen3-30B-A3B, the first-token logits match llama.cpp to about 1e-5. `make validate-moe-safetensors` keeps two layers of the published BF16 and MLX 4-bit Qwen3-30B-A3B (`scripts/truncate-safetensors.py`, which needs only the shards holding them) and checks them against mlx-lm with F32 parameters: the same greedy IDs on three prompts, logits within 0.001.

## Limitations

- One prompt at a time, greedy decoding only, no chat templates, no server.
- Dense: a budget below the model size rereads the uncached weights for every token, so decode is bound by storage speed.
- Mixture of experts: only Qwen3 MoE routing: no shared experts, sigmoid gating or hybrid recurrent layers. ONNX gate and up experts are interleaved in the file, so reading one also reads the other's rows, which the read of the other then finds in the page cache (see Validation). Expert reads do not yet overlap with compute. Real models are checked on truncated copies, not on all 48 layers.
- Split GGUF files and the IQ quantizations are not supported, which rules out the largest MoE models.
- Safetensors and ONNX: no rope scaling, and F16, BF16 and affine weights always use F32 activations. With several end tokens, generation stops only at the first.
- The Metal backend has not been verified on a GPU. CUDA is not implemented.
