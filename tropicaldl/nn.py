"""Small framework-independent layer and exact reference backward pass."""
from __future__ import annotations

from collections.abc import Sequence
from .algebra import NEG_INF, logsumexp, logsumexp_weights, max_plus_matvec


class TropicalLinear:
    """Max-plus affine layer y_i=max_j(x_j + weight[i][j]).

    The hard backward pass uses first-index argmax subgradients. The soft
    backward pass differentiates the temperature-smoothed LogSumExp layer.
    """
    def __init__(self, weights: Sequence[Sequence[float]]):
        self.weights = [list(map(float, row)) for row in weights]
        width = len(self.weights[0]) if self.weights else 0
        if any(len(row) != width for row in self.weights):
            raise ValueError("weights must be rectangular")

    def forward(self, x: Sequence[float], tau: float = 0.0):
        if self.weights and len(x) != len(self.weights[0]):
            raise ValueError("input width does not match weight matrix")
        if tau < 0:
            raise ValueError("tau must be >= 0")
        if tau == 0:
            y, argmax = max_plus_matvec(self.weights, x)
            return y, {"x": list(x), "argmax": argmax, "tau": 0.0}
        y = [logsumexp([w + float(v) for w, v in zip(row, x)], tau)
             for row in self.weights]
        return y, {"x": list(x), "tau": float(tau)}

    def backward(self, grad_y: Sequence[float], cache: dict):
        if len(grad_y) != len(self.weights):
            raise ValueError("grad_y width does not match output width")
        width = len(cache["x"])
        grad_x = [0.0] * width
        grad_w = [[0.0] * width for _ in self.weights]
        tau = cache["tau"]
        for i, upstream in enumerate(grad_y):
            if tau == 0.0:
                j = cache["argmax"][i]
                if j >= 0:
                    grad_x[j] += float(upstream)
                    grad_w[i][j] += float(upstream)
            else:
                logits = [w + x for w, x in zip(self.weights[i], cache["x"])]
                probs = logsumexp_weights(logits, tau)
                for j, p in enumerate(probs):
                    g = float(upstream) * p
                    grad_x[j] += g
                    grad_w[i][j] += g
        return grad_x, grad_w
