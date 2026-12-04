# Tropical-DL Platform Architecture

## Contract

The pure-Python package in `tropicaldl/` is the semantic reference. Optimized
backends must match its edge-case behavior before they are considered compatible.
This branch is additive: existing kernels, paper, and original workflow are not
rewritten.

## Algebra

The core distinguishes tropical addition (`max`) from tropical multiplication
(ordinary addition). The soft operator is

```text
LSE_tau(x) = m + tau * log(sum(exp((x_i - m) / tau)))
m = max(x_i)
```

where `tau > 0`. Empty input and all-`-inf` input produce `-inf`.
NaN and positive infinity are rejected. Hard argmax ties choose the first index.

## Differentiation

At `tau = 0`, the reference backward pass selects the first maximizing index.
This is one valid subgradient convention, not a claim that the hard max is
differentiable at ties. For `tau > 0`, gradients use normalized exponential
weights. Tests should compare backend gradients to finite differences away from
nondifferentiable points.

## Graph IR

`tropicaldl.ir` supplies named nodes, dependency validation, cycle detection,
and deterministic topological ordering. It is intentionally a small foundation,
not yet a optimizing compiler. Shape inference, graph rewrites, memory planning,
and kernel fusion are follow-on milestones.

## Backend conformance roadmap

1. CPU semantic oracle (this branch).
2. Triton backend: hard and stable soft reductions; compare forward and gradients.
3. CUDA backend: warp reductions, multi-warp reductions for wide dimensions,
   explicit launch validation and deterministic tie policy.
4. Quantized backend: define accumulator width, saturation, scaling, and exact
   integer semantics before performance claims.
5. Compiler: shape-specialized plans, fusion, and measured cost model.

## Proof discipline

The current Lean file in the base branch contains placeholders and trivial
propositions. No formal guarantee is claimed by this document. Future Lean
work must prove statements with explicit hypotheses (finite dimensions,
nonempty reductions, norm definitions, and weight constraints) and CI must
compile the exact theorem target without `sorry`.

## Performance discipline

No speedup is implied by algebraic operation counts. Benchmarks must disclose
GPU model, driver, CUDA/Triton versions, tensor shapes, dtype, warm-up, repeats,
synchronization, baseline implementation, and correctness tolerance.
