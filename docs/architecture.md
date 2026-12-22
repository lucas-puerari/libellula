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

- Architectures: dense `gemma4`, `llama`, `mistral3`, `muse-glimmer`, `qwen2` and `qwen3`, and mixture-of-experts `gemma4`, `glm4moe`, `qwen3moe` and `qwen4exp`. All but `gemma4` and `qwen4exp` share attention and differ only in the feed-forward block (see below). Qwen2 adds Q, K and V biases. Qwen3 normalizes each query and key head. Qwen models rotate split halves of each head and the others rotate adjacent pairs.
- Muse Glimmer (GGUF only) also normalizes the embedding and each block's output, multiplies the attention output by a sigmoid gate computed from the layer input, and scales and soft-caps the logits. Most of its layers attend to a sliding window and rotate queries and keys; the others attend to the whole sequence without rotation. The KV cache still keeps every position of every layer.
- GLM-4.5 (`glm4moe`, GGUF only) uses the shared layer with biases on queries, keys and values, optional query and key norms, and rotation of the first half of each head. Its first layers are dense. In the others a sigmoid scores each expert, a learned bias shifts which experts are chosen but not their weights, and a shared expert that every token uses is added to the routed ones. The block that predicts further tokens is not used.
- Gemma 4 (`gemma4`, GGUF only) has its own decoder in `decoder/gemma.rs`. Most layers attend to a sliding window and the others to the whole sequence; the two kinds have their own head width, KV heads and rotation, and the KV cache still keeps every position. A layer without a value projection uses its keys, before their norm, as values. Queries, keys and values are normalized, so attention scores are not scaled. The feed-forward block gates with GELU (tanh approximation); mixture-of-experts layers add the routed experts to it, with a router that reads the residual state, a scale per expert and separate norms. Expert gate and up matrices may be stored apart or as one matrix per expert. Models with shared KV layers or per-layer embeddings (the E2B and E4B sizes) are refused.
- Qwen4 (`qwen4exp`, GGUF only) has its own decoder in `decoder/hybrid/`. Four parallel residual streams replace the layer norms: a low-rank gate mixes them before each block and learned weights add the block's output back to each. Three layers in four use linear attention, whose state (a matrix per value head and the last inputs of a short convolution) has a fixed size; the others use attention with a KV cache, an output gate and rotation of the first quarter of each head. One layer adds embeddings of the last two and three tokens, hashed into a table that Libellula reads by row and never caches. Each layer also has a shared expert, scaled by a sigmoid gate, next to the routed ones. The full-attention layers of the model select positions sparsely; up to the budget in the file (2,048 positions in Qwen4-35B-A3B) that selection keeps everything, so Libellula computes plain attention and refuses longer requests. The token prediction block is ignored. Only files with merged projections (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), as llama.cpp's converter writes them, load.
- Weight formats: F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K, chosen per tensor, and affine weights (4 or 8 bits, groups of 32, 64 or 128, BF16, F16 or F32 scales, with MLX biases, ONNX zero points or, for symmetric ONNX codes, the middle code as zero point). Embeddings are decoded one row at a time. A missing output matrix reuses the embedding.
- Safetensors (Hugging Face or MLX) and ONNX directories are translated on load into the GGUF tensor names and metadata keys, so the decoder does not depend on the format. Safetensors and ONNX map `qwen2`, `qwen3` and `qwen3_moe`; HF weights rotate split halves. A matrix with MLX scales and biases is affine; any other matrix is read in its stored F32, F16 or BF16. A `quantization_config` without MLX's `quantization` (GPTQ, AWQ, FP8) is rejected.
- A split GGUF (`<name>-00001-of-00003.gguf`, as llama.cpp's `gguf-split` writes it) is opened by its first part, and the others must be next to it. Libellula checks each part's number and the total of tensors. `inspect` describes one part at a time.
- Shard and external data file names come from the model, so Libellula accepts only plain file names inside the model directory.
- ONNX graphs are not interpreted. Libellula reads the `MatMulNBits` and `GatherBlockQuantized` weights, the attention biases of `Add` nodes and the norms, and rejects graphs with other operators or with attention settings that differ from `config.json`. A matrix's role comes from its node name (`/model/layers.0/attn/q_proj/...`), which onnx-community exports and the ONNX Runtime GenAI builder both derive from the module path, and the graph's edges must connect those roles as the decoder does: each projection reads its layer's norm, q, k and v reach attention in that order through their own norms (or packed, without norms), the output projection reads its layer's attention, SiLU applies to the gate and not the up product, and experts follow their layer's router. Reshapes, casts and biases between them are allowed; residuals and the rest of the graph are not traced. Fused `qkv_proj` and `gate_up_proj` matrices and their biases are split by rows into the separate GGUF tensors. The embedding and head may share codes in either direction, and an unquantized embedding is a plain `Gather`. A `QMoE` node holds a layer's experts: symmetric codes on the `MatMulNBits` grid, fused gate and up rows interleaved (gate, up, gate, up), which Libellula reads as two matrices taking every other row, zero or no biases, SwiGLU, and softmax top-k routing renormalized as Qwen3 does; its router is a `MatMulNBits` named `moe/router`. Other activations, routing, zero points and non-zero biases are rejected. The rotary base comes from the graph's cos and sin tables, which ONNX Runtime applies even where they disagree with `config.json`.
- The tokenizer reads the vocabulary from the GGUF file or `tokenizer.json` (Tekken, Qwen2, Qwen4, GLM-4, GPT-4o or Gemma 4 BPE; the last four from GGUF only) and does plain completion without a chat template. Generation is greedy: the largest logit wins and ties go to the lowest ID.

## Memory budget

`--memory` covers the KV cache for the whole request, activations for the prompt batch, norm weights, the weight cache (`--cache`) and at least one streamed weight block. Libellula reserves all of these before the first forward pass and fails early if a weight row does not fit. Tokenizer tables, metadata, thread stacks, allocator overhead and the OS page cache are outside the budget, so process RSS is higher.

## Weights

Each projection is a contiguous byte range of the file. Split GGUF files, sharded safetensors and ONNX external data are laid end to end in one offset space, so several files read like one. MLX and ONNX store a quantized matrix as two or three tensors (codes, scales, and biases or zero points unless the codes are symmetric); Libellula gives it a virtual range past the end of the last file and assembles each row from the three tensors when it is read, so caching and streaming work the same without converting the model. The weight cache keeps whole packed matrices, keyed by file offset, up to `--cache` bytes and 131,072 entries.

| Policy | When the cache is full |
|---|---|
| `pinned` (default) | Keep what is resident and stream the rest. Loads every matrix that fits before the first token. |
| `lru` | Evict the least recently used matrices. |
| `lfu` | Evict the least frequently used matrices, oldest first on ties. |
| `adaptive` | Admit a matrix only if it was used more often than every matrix it would evict, over the last 4,096 accesses. |

A matrix the cache rejects is streamed in row blocks through its own I/O scheduler. The experts of a layer are an exception: those not cached, rejected ones included, are read concurrently into temporary buffers when they all fit in the budget left for streaming. In decode, the experts already in memory are computed during those reads. Sequential reads are the default. `--prefetch` reads the next block while the current one is computed, and `--adaptive` chooses between the two from measured timings. Prefetch only helped large projections at mid-size budgets in our tests, so it is off by default.

## Execution

- **Scoped workers (default):** each projection splits its rows across up to `--threads` threads with F32 activations.
- **Pool (`--pool`, `--q8`):** workers persist for the whole request and take rows from a shared cursor. Projections that share an input (Q, K and V; gate and up) run as one job once they are cached.
- **Q8 activations (`--q8`):** inputs to Q4_K and Q6_K matrices are quantized to Q8_K once per job, as in llama.cpp's CPU path, and multiplied with integer dot products. Greedy output can differ from F32 after many tokens.
- **Prompt batches (`--prefill-batch N`, up to 512):** each weight block is read once and applied to up to N prompt positions. On CPUs with i8mm (Apple M2 and later), Q8 batches multiply two rows by two positions with one SMMLA instruction. Libellula detects i8mm at run time. On x86-64, Q8 kernels use AVX2 when the CPU has it, also detected at run time; there is no AVX-512 or VNNI version. All kernels return identical bits, and a test compares them.
- **Attention:** keys and values are F32. Each KV head's history is split into chunks of 64 keys whose partial softmax results merge in key order, so output does not depend on the thread count.

The workspace denies `unsafe`. The exceptions are `neon.rs`, `i8mm.rs` and `avx2.rs` in `crates/cpu/src/q8/` and `crates/cpu/src/fused/avx2.rs`. Their unsafe code is limited to vector loads from fixed-size arrays, calls to `#[target_feature]` functions and one register-only `smmla` instruction written as inline assembly, because Rust has no stable intrinsic for it. Libellula detects dotprod, i8mm, AVX2 and FMA at run time, and each module hands out its kernels only after that check, so a CPU without them keeps the portable kernels. Attention uses fused multiply-add, which the x86-64 baseline lacks: without the FMA version every element would cost a library call.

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

Only a few experts run per token, so a cache much smaller than the file can hold the experts a prompt keeps using. Large prompt batches matter more than for dense models, because a long prompt reaches most experts in every batch. For a model with experts, in any format, Libellula therefore defaults to `adaptive` and a prompt batch of 512 unless you set them.

## Validation

Tests do not depend on any published model: they build the models they read in code.

- Every production line and function in the workspace is covered by tests (`make check`).
- Each weight format decodes blocks built from known codes exactly, and its dot products match F64 sums in both accumulation orders. The SMMLA, dot-product and portable Q8 kernels return identical bits.
- Synthetic models: random safetensors (unquantized and MLX, single file and sharded) and ONNX models of 11 layers, so layer numbers reach two digits, must generate what their dequantized F32 GGUF copies generate. A GGUF model split in two or three parts must generate what the single file generates.
- Gemma 4, GLM-4.5, Muse Glimmer and Qwen4: random models of each must give llama.cpp's F32 logits, recorded in the test. The Gemma 4 and Muse Glimmer prompts are longer than their windows; Gemma 4, GLM-4.5 and Qwen4 give them in one chunk, in several and token by token.
- Mixture of experts: synthetic GGUF, Hugging Face, MLX and ONNX models check routing in every execution mode.
- The GGUF, safetensors and ONNX parsers are fuzzed (`make fuzz`).

## Limitations

- One prompt at a time, greedy decoding only, no chat templates, no server.
- Dense: a budget below the model size rereads the uncached weights for every token, so decode is bound by storage speed.
- Mixture of experts: only Gemma 4, GLM-4.5, Qwen3 MoE and Qwen4 routing. Qwen4 requests are limited to the length where its sparse attention keeps every position. ONNX gate and up experts are interleaved in the file, so reading one also reads the other's rows, which the read of the other then usually finds in the page cache.
- The IQ quantizations are not supported.
- Safetensors and ONNX: no rope scaling, and F16, BF16 and affine weights always use F32 activations. With several end tokens, generation stops only at the first.
- The Metal backend has not been verified on a GPU. CUDA is not implemented.
