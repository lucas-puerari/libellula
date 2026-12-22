## Summary

The problem and the smallest change that solves it.

## Checks

- [ ] `make check` passes, with 100% line and function coverage
- [ ] The reference checks of every format the change touches pass, for dense and mixture-of-experts models (see `CONTRIBUTING.md`)
- [ ] Performance claims state the hardware, the commands and the median of alternating runs against `main`, with raw output
- [ ] README, `docs/architecture.md` and the `[Unreleased]` section of `CHANGELOG.md` describe any change a user sees
- [ ] No models, binaries or scripts that download data, and benchmark output only in `docs/benchmarks/`
