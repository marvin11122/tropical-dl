# Tropical-DL Platform Core (experimental)

This branch adds a backend-independent semantic core without replacing the
existing CUDA/Triton experiments.

## Quick start

```bash
python -m unittest discover -s tests -v
```

The `tropicaldl` package currently provides:
- explicit max-plus scalar and matrix-vector operations;
- numerically stable temperature-smoothed LogSumExp;
- deterministic hard argmax subgradients and soft gradients;
- a minimal dependency-checked graph IR;
- a CPU-only conformance test suite.

See [docs/PLATFORM_ARCHITECTURE.md](docs/PLATFORM_ARCHITECTURE.md) for semantics,
scope, and backend roadmap.

**Status:** reference implementation and unit tests added. CUDA/Triton parity,
Lean proofs, real MNIST training, and performance claims remain unverified.
