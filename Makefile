.DEFAULT_GOAL := help
.PHONY: help setup build fmt fmt-check lint test coverage check deny demo clean

COV_ENV := CARGO_LLVM_COV_TARGET_DIR="$(CURDIR)/target/coverage"
# SMMLA kernels only execute on CPUs with i8mm, so other hosts cannot cover
# them. Their results are compared bit for bit with the NEON kernels.
I8MM := $(shell sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || (grep -qw i8mm /proc/cpuinfo 2>/dev/null && echo 1))
COV_IGNORE := /tests/$(if $(filter 1,$(I8MM)),,|/i8mm\.rs$$)
COV_FLAGS := --ignore-filename-regex '$(COV_IGNORE)' --fail-under-lines 100 --fail-under-functions 100 --fail-uncovered-lines 0 --fail-uncovered-functions 0 --show-missing-lines

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-26s%s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Prepare a fresh checkout and install local Git hooks
	@command -v lefthook >/dev/null || { echo "Install lefthook first (brew install lefthook on macOS)"; exit 1; }
	@cargo llvm-cov --version >/dev/null 2>&1 || cargo install cargo-llvm-cov --version 0.9.1 --locked
	@test -e .git || git init -b feature/bootstrap
	lefthook install

build: ## Build the full workspace
	cargo build --workspace --locked --all-targets

fmt: ## Format Rust sources and tests
	cargo fmt --all

fmt-check: ## Check formatting without modifying files
	cargo fmt --all -- --check

lint: ## Treat all Clippy warnings as errors
	cargo clippy --workspace --locked --all-features --all-targets -- -D warnings

test: ## Run integration tests
	cargo test --workspace --locked --all-features

coverage: ## Run tests and require every production line to be covered (OPEN=1 for HTML)
	$(COV_ENV) cargo llvm-cov clean --workspace
	$(COV_ENV) cargo llvm-cov --workspace --locked --all-features $(COV_FLAGS)
	@if [ -n "$(OPEN)" ]; then $(COV_ENV) cargo llvm-cov report --ignore-filename-regex '$(COV_IGNORE)' --html --open; fi

check: fmt-check lint coverage ## Run the pre-commit and CI checks

deny: ## Check dependency licenses, sources, bans and advisories
	cargo deny check

demo: ## Verify a 16 MiB matrix using a 1 MiB tensor budget
	cargo run --release --locked --bin libellula -- benchmark memory --memory 1MiB

clean: ## Remove Cargo outputs
	cargo clean

LM_MODELS ?= $(HOME)/.lmstudio/models/lmstudio-community
GEMMA_DIR ?= $(LM_MODELS)/gemma-4-E2B-it-MLX-4bit
MINISTRAL_FILE ?= $(LM_MODELS)/Ministral-3-3B-Instruct-2512-GGUF/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf

.PHONY: validate-matvec validate-gemma validate-ministral validate-generation demo-generation
demo-generation: ## Complete a short prompt using the local Ministral GGUF
	cargo run --release --locked --bin libellula -- generate "$(MINISTRAL_FILE)" --prompt "The chemical symbol for gold is" --max-tokens 6 --memory 16MiB

validate-generation: ## Check tokenizer, greedy IDs and logits on local Ministral 3 3B
	LIBELLULA_MODEL="$(MINISTRAL_FILE)" cargo test --release --locked -p libellula-inference --test tokenizer --test ministral -- --ignored --nocapture


validate-matvec: ## Check packed weights against Python (MODEL=... TENSOR=...)
	@test -n "$$MODEL" && test -n "$$TENSOR" || { echo "Set MODEL and TENSOR"; exit 1; }
	python3 scripts/validate-matvec.py

validate-gemma: ## Validate an MLX affine projection from local LM Studio weights
	$(MAKE) validate-matvec MODEL="$(GEMMA_DIR)" TENSOR=language_model.model.layers.0.self_attn.q_proj

validate-ministral: ## Validate a GGUF Q4_K projection from local LM Studio weights
	$(MAKE) validate-matvec MODEL="$(MINISTRAL_FILE)" TENSOR=blk.0.attn_k.weight

.PHONY: benchmark benchmark-kernels benchmark-io benchmark-adaptive benchmark-model
benchmark: ## Compare all CPU layouts across memory budgets and sources
	cargo build --locked --release --bin libellula
	python3 scripts/benchmark.py "$${CARGO_TARGET_DIR:-target}/release/libellula"

benchmark-kernels: ## Compare all packed scalar and auto reductions on RAM and file inputs
	cargo build --locked --release --bin libellula
	python3 scripts/benchmark.py "$${CARGO_TARGET_DIR:-target}/release/libellula" --compare-kernels

benchmark-io: ## Compare sequential reads and bounded one-block prefetch
	cargo build --locked --release --bin libellula
	python3 scripts/benchmark.py "$${CARGO_TARGET_DIR:-target}/release/libellula" --compare-io

benchmark-adaptive: ## Compare adaptive and fixed I/O including initial trials
	cargo build --locked --release --bin libellula
	python3 scripts/benchmark.py "$${CARGO_TARGET_DIR:-target}/release/libellula" --compare-adaptive

benchmark-model: ## Time a local projection (MODEL=... TENSOR=...)
	LIBELLULA_BENCH=1 $(MAKE) validate-matvec

METAL_RUNNER := target/metal/runner
METAL_SHADER := $(CURDIR)/backends/metal/matvec.metal
.PHONY: check-metal benchmark-metal

$(METAL_RUNNER): backends/metal/runner.mm backends/metal/matvec.metal
	@mkdir -p target/metal
	xcrun clang++ -std=c++20 -Wall -Wextra -Werror -fobjc-arc -O3 -framework Foundation -framework Metal $< -o "$@"

check-metal: export LIBELLULA_METAL_MODE := --check-math
check-metal: $(METAL_RUNNER) ## Check shader arithmetic on CPU (macOS, optional MODEL and TENSOR)

benchmark-metal: export LIBELLULA_METAL_MODE := $(METAL_SHADER)
benchmark-metal: export LIBELLULA_BENCH := 1
benchmark-metal: $(METAL_RUNNER) ## Compare CPU and Metal (macOS, optional MODEL and TENSOR)

check-metal benchmark-metal: export LIBELLULA_METAL_RUNNER := $(CURDIR)/$(METAL_RUNNER)
check-metal benchmark-metal:
ifeq ($(strip $(MODEL)$(TENSOR)),)
	SEED="$${SEED:-42}" python3 scripts/validate-matvec.py --synthetic
else
	$(MAKE) validate-matvec
endif

.PHONY: fuzz
FUZZ_TIME ?= 60
fuzz: ## Fuzz the GGUF, safetensors and ONNX parsers with cargo-fuzz on nightly (TARGET=one, FUZZ_TIME seconds each)
	python3 -I fuzz/seeds.py fuzz/corpus
	cd fuzz && for target in $${TARGET:-gguf safetensors onnx}; do \
		cargo +nightly fuzz run "$$target" "corpus/$$target" -- -max_total_time=$(FUZZ_TIME) -rss_limit_mb=2048 || exit 1; \
	done

.PHONY: benchmark-inference
benchmark-inference: ## Compare threads and cache policies on one GGUF (optional MODEL, THREADS and RUNS)
	cargo build --locked --release --bin libellula
	python3 scripts/benchmark-inference.py "$${CARGO_TARGET_DIR:-target}/release/libellula" "$${MODEL:-$(MINISTRAL_FILE)}" --threads "$${THREADS:-8}" --runs "$${RUNS:-3}"

QWEN_FILE ?= $(CURDIR)/.local/models/Qwen3-0.6B-Q4_K_M.gguf
QWEN_Q2_FILE ?= $(CURDIR)/.local/models/Qwen3-0.6B-Q2_K.gguf
QWEN_Q3_FILE ?= $(CURDIR)/.local/models/Qwen3-0.6B-Q3_K_M.gguf
MLX_DIR ?= $(CURDIR)/.local/models/Qwen3-0.6B-MLX-4bit
MLX_QWEN2_DIR ?= $(CURDIR)/.local/models/Qwen2.5-0.5B-Instruct-MLX-4bit
HF_DIR ?= $(CURDIR)/.local/models/Qwen3-0.6B-HF
HF_QWEN2_DIR ?= $(CURDIR)/.local/models/Qwen2.5-0.5B-Instruct-HF
MOE_HF_DIR ?= $(CURDIR)/.local/models/Qwen3-30B-A3B-HF-2L
MOE_MLX_DIR ?= $(CURDIR)/.local/models/Qwen3-30B-A3B-MLX-2L
ONNX_DIR ?= $(CURDIR)/.local/models/Qwen3-0.6B-ONNX-int4
ONNX_QWEN2_DIR ?= $(CURDIR)/.local/models/Qwen2.5-0.5B-Instruct-ONNX-builder
ONNX_INT8_DIR ?= $(CURDIR)/.local/models/Qwen3-0.6B-ONNX-builder-int8
ONNX_MOE_DIR ?= $(CURDIR)/.local/models/Qwen3-30B-A3B-ONNX-2L
.PHONY: fetch-qwen validate-qwen fetch-low-bit validate-low-bit fetch-safetensors validate-safetensors fetch-moe-safetensors validate-moe-safetensors fetch-onnx validate-onnx export-onnx validate-onnx-builder export-onnx-moe validate-onnx-moe validate-onnx-moe-export benchmark-beta package-beta
fetch-qwen: ## Download or verify the pinned Qwen3 0.6B GGUF
	bash scripts/fetch-qwen.sh

validate-qwen: ## Check the Qwen3 tokenizer and greedy generation against reference IDs
	LIBELLULA_MODEL="$(abspath $(QWEN_FILE))" LIBELLULA_QWEN_MODEL="$(abspath $(QWEN_FILE))" cargo test --release --locked -p libellula-inference --test tokenizer --test qwen3 -- --ignored --nocapture

fetch-low-bit: ## Download or verify the pinned Qwen3 0.6B Q2_K and Q3_K_M GGUF files
	bash scripts/fetch-qwen.sh 0.6B-Q2_K
	bash scripts/fetch-qwen.sh 0.6B-Q3_K_M

validate-low-bit: ## Check Q2_K and Q3_K greedy IDs and logits against llama.cpp on F32 copies
	LIBELLULA_QWEN_Q2_MODEL="$(abspath $(QWEN_Q2_FILE))" LIBELLULA_QWEN_Q3_MODEL="$(abspath $(QWEN_Q3_FILE))" \
	cargo test --release --locked -p libellula-inference --test qwen3 low_bit -- --ignored --nocapture

fetch-safetensors: ## Download or verify the pinned Qwen3 0.6B and Qwen2.5 0.5B safetensors directories (MLX 4-bit and BF16)
	bash scripts/fetch-qwen.sh 0.6B-MLX
	bash scripts/fetch-qwen.sh 2.5-0.5B-MLX
	bash scripts/fetch-qwen.sh 0.6B-HF
	bash scripts/fetch-qwen.sh 2.5-0.5B-HF

validate-safetensors: ## Check safetensors loading, MLX 4-bit and BF16, against mlx-lm references
	LIBELLULA_MLX_MODEL="$(abspath $(MLX_DIR))" LIBELLULA_MLX_QWEN2_MODEL="$(abspath $(MLX_QWEN2_DIR))" \
	LIBELLULA_HF_MODEL="$(abspath $(HF_DIR))" LIBELLULA_HF_QWEN2_MODEL="$(abspath $(HF_QWEN2_DIR))" \
	cargo test --release --locked -p libellula-inference --test safetensors -- --ignored --nocapture --skip moe

fetch-moe-safetensors: ## Download the Qwen3-30B-A3B shards (BF16 5 GB, MLX 4-bit 6.5 GB) and keep two layers of each
	bash scripts/fetch-qwen.sh 30B-A3B-HF-parts
	bash scripts/fetch-qwen.sh 30B-A3B-MLX-parts
	python3 -I scripts/truncate-safetensors.py .local/models/Qwen3-30B-A3B-HF-parts $(MOE_HF_DIR) 2
	python3 -I scripts/truncate-safetensors.py .local/models/Qwen3-30B-A3B-MLX-parts $(MOE_MLX_DIR) 2

validate-moe-safetensors: ## Check two-layer Qwen3-30B-A3B safetensors (BF16 and MLX 4-bit) against mlx-lm references
	LIBELLULA_MOE_HF_MODEL="$(abspath $(MOE_HF_DIR))" LIBELLULA_MOE_MLX_MODEL="$(abspath $(MOE_MLX_DIR))" \
	cargo test --release --locked -p libellula-inference --test safetensors moe -- --ignored --nocapture

fetch-onnx: ## Download or verify the pinned Qwen3 0.6B ONNX Runtime GenAI directory
	bash scripts/fetch-qwen.sh 0.6B-ONNX

validate-onnx: ## Check ONNX loading against ONNX Runtime GenAI references
	LIBELLULA_ONNX_MODEL="$(abspath $(ONNX_DIR))" cargo test --release --locked -p libellula-inference --test onnx pinned -- --ignored --nocapture

export-onnx: fetch-safetensors ## Export Qwen2.5 0.5B (int4) and Qwen3 0.6B (int8) with the pinned ONNX Runtime GenAI builder (set PYTHON)
	bash scripts/export-onnx.sh "$(HF_QWEN2_DIR)" "$(ONNX_QWEN2_DIR)" int4 32 2b540b8576f5441fec8ec66781ae25af7cb9c446873b6f30dc0581ad78a6c557
	bash scripts/export-onnx.sh "$(HF_DIR)" "$(ONNX_INT8_DIR)" int8 64 5aa38f67ce62122ce981adb1bf4a754bce058070d4add96c8e8b1c0ee44b661b

validate-onnx-builder: ## Check the builder exports against ONNX Runtime GenAI references
	LIBELLULA_ONNX_QWEN2_MODEL="$(abspath $(ONNX_QWEN2_DIR))" LIBELLULA_ONNX_INT8_MODEL="$(abspath $(ONNX_INT8_DIR))" \
	cargo test --release --locked -p libellula-inference --test onnx builder -- --ignored --nocapture

export-onnx-moe: ## Export the two-layer Qwen3-30B-A3B (from fetch-moe-safetensors) to ONNX QMoE, int4 (set PYTHON)
	bash scripts/export-onnx.sh "$(MOE_HF_DIR)" "$(ONNX_MOE_DIR)" int4 32 d71caea27ecb6bc1921179dfb3a6be41555349884ecb5825a8022d2a79c2a1e2

validate-onnx-moe: ## Check the two-layer Qwen3-30B-A3B ONNX QMoE export against ONNX Runtime GenAI
	LIBELLULA_ONNX_MOE_MODEL="$(abspath $(ONNX_MOE_DIR))" cargo test --release --locked -p libellula-inference --test onnx moe -- --ignored --nocapture

validate-onnx-moe-export: ## Check the ONNX QMoE export's routers and experts against the two-layer Qwen3-30B-A3B it came from (set PYTHON)
	"$${PYTHON:-python3}" -I scripts/check-onnx-moe-export.py "$(ONNX_MOE_DIR)" "$(MOE_HF_DIR)"

benchmark-beta: ## Compare the three CPU engines on Qwen3 (see docs/benchmarks.md)
	cargo build --locked --release --bin libellula
	python3 scripts/benchmark-beta.py --model "$(QWEN_FILE)"

package-beta: ## Build the host binary and release archive with a SHA-256 checksum
	bash scripts/package-beta.sh

.PHONY: smoke-beta
smoke-beta: package-beta ## Verify and exercise the unpacked CLI without a model
	bash scripts/smoke-beta.sh
