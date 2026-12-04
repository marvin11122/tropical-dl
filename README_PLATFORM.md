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
- a dependency-checked graph IR and executable pure-Python reference interpreter;
- shape checks, missing-feed errors, and explicit refusal to pretend CUDA/Triton execute;
- CPU unit tests, including a central finite-difference gradient check.

Example:

```python
from tropicaldl.ir import Graph, Node, Op
from tropicaldl.runtime import execute

graph = Graph()
graph.add(Node("weights", Op.INPUT, shape=(2, 2)))
graph.add(Node("x", Op.INPUT, shape=(2,)))
graph.add(Node("scores", Op.MAX_PLUS, ("weights", "x"), shape=(2,)))
plan = graph.compile(("scores",), backend="reference")
print(execute(plan, {"weights": [[1, 0], [0, 2]], "x": [2, 3]}))
# {"scores": [3.0, 5.0]}
```

See [docs/PLATFORM_ARCHITECTURE.md](docs/PLATFORM_ARCHITECTURE.md) for semantics,
scope, and backend roadmap.

**Status:** reference interpreter and tests are implemented. CUDA/Triton execution
and parity, Lean proofs, real MNIST training, and performance claims remain unverified.
