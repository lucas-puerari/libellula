# Contributing

Libellula is a CPU engine that generates a greedy completion of one prompt within a fixed memory budget. Changes that keep it small, correct and measurable are welcome. For a new feature, a new format or a new architecture, open an issue first so the scope is agreed before the code is written.

## Setup

Install Rust with rustup (the toolchain is pinned in `rust-toolchain.toml`) and [Lefthook](https://lefthook.dev) 2, then:

```sh
make setup    # installs cargo-llvm-cov and the Git hooks
make help     # lists every target
```

## Checks

`make check` runs `cargo fmt`, Clippy with warnings as errors, the tests and a coverage gate: every production line and function must be covered, closures included. The pre-commit hook runs the same checks on staged Rust changes, and CI runs them on macOS and Linux, plus the tests on Windows, the i8mm kernels on an emulated Arm CPU and `make deny` (dependency licenses, sources and advisories).

The model parsers read files from untrusted sources. A change to `crates/gguf` or `crates/inference/src/format` is fuzzed in CI for a minute per format, and weekly for longer; `make fuzz` runs the same targets locally with [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) on a nightly toolchain (`TARGET=gguf`, `FUZZ_TIME=600`). A crash is saved in `fuzz/artifacts/`; add the input that caused it as a regression test next to the parser's other malformed-input tests.

The workspace denies `unsafe`. The only exceptions are the Arm kernels in `crates/cpu/src/q8/neon.rs` and `crates/cpu/src/q8/i8mm.rs`; see [architecture](docs/architecture.md) before touching them.

## Correctness against references

Unit tests use synthetic models. A change to loading, tokenization, numerics or a kernel must also pass the reference checks for the formats it touches, each against an independent implementation. Dense and mixture-of-experts models get equal weight: a change to a shared path is checked on both.

| Area | Targets |
|---|---|
| GGUF | `make validate-qwen` (dense), `make validate-generation` (Ministral 3 3B, local file) |
| Safetensors and MLX | `make validate-safetensors` (dense), `make validate-moe-safetensors` (MoE) |
| ONNX | `make validate-onnx`, `make validate-onnx-builder` (dense), `make validate-onnx-moe` and `make validate-onnx-moe-export` (MoE) |

The `fetch-*` and `export-*` targets download or build the pinned inputs; the MoE ones need several GB of disk. [Architecture](docs/architecture.md#validation) describes what each check compares and its tolerance.

## Performance claims

A pull request that claims a speedup states the hardware, the exact commands and the median of several runs, measured against `main` on the same machine in alternating runs, with the raw output. `libellula benchmark inference --csv` writes one row per run; [benchmarks](docs/benchmarks.md) shows the method used for the published numbers.

## Branches, commits and pull requests

- Branch names are `type/name`, with type one of `feature`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `build`, `ci` or `release`. The hooks refuse commits to `main`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org).
- One change per pull request. Pull requests are squash-merged after CI passes.
- Update the README, `docs/architecture.md` and the `[Unreleased]` section of `CHANGELOG.md` when behavior a user sees changes.
- Do not commit models, binaries or benchmark output other than the data behind `docs/benchmarks.md`.

## License

By contributing you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), as section 5 of the license states.
