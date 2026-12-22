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
	python3 scripts/validate-matvec.py
endif

.PHONY: fuzz
FUZZ_TIME ?= 60
fuzz: ## Fuzz the GGUF, safetensors and ONNX parsers with cargo-fuzz on nightly (TARGET=one, FUZZ_TIME seconds each)
	python3 -I fuzz/seeds.py fuzz/corpus
	cd fuzz && for target in $${TARGET:-gguf safetensors onnx}; do \
		cargo +nightly fuzz run "$$target" "corpus/$$target" -- -max_total_time=$(FUZZ_TIME) -rss_limit_mb=2048 || exit 1; \
	done

.PHONY: package-beta smoke-beta
package-beta: ## Build the host binary and release archive with a SHA-256 checksum
	bash scripts/package-beta.sh

smoke-beta: package-beta ## Verify and exercise the unpacked CLI without a model
	bash scripts/smoke-beta.sh
