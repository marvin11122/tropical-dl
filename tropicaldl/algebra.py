"""Numerically explicit tropical algebra reference operations."""
from __future__ import annotations

import math
from collections.abc import Sequence

NEG_INF = float("-inf")


def _finite_or_neg_inf(x: float) -> float:
    x = float(x)
    if math.isnan(x) or x == float("inf"):
        raise ValueError("values must be finite or -inf")
    return x


def tropical_add(a: float, b: float) -> float:
    """Tropical addition (max), with -inf as the additive identity."""
    return max(_finite_or_neg_inf(a), _finite_or_neg_inf(b))


def tropical_mul(a: float, b: float) -> float:
    """Tropical multiplication (ordinary addition), guarding undefined infs."""
    a, b = _finite_or_neg_inf(a), _finite_or_neg_inf(b)
    if a == NEG_INF or b == NEG_INF:
        return NEG_INF
    return a + b


def logsumexp(values: Sequence[float], tau: float = 1.0) -> float:
    """Stable soft maximum: tau * log(sum(exp(x / tau))).

    Empty input is -inf. tau must be strictly positive. NaN/+inf are rejected;
    -inf entries are valid and contribute zero mass.
    """
    if not tau > 0.0 or not math.isfinite(tau):
        raise ValueError("tau must be finite and > 0")
    xs = [_finite_or_neg_inf(v) for v in values]
    if not xs:
        return NEG_INF
    m = max(xs)
    if m == NEG_INF:
        return NEG_INF
    return m + tau * math.log(math.fsum(math.exp((x - m) / tau)
                                         for x in xs if x != NEG_INF))


def logsumexp_weights(values: Sequence[float], tau: float = 1.0) -> list[float]:
    """Derivative of logsumexp with respect to each input."""
    if not tau > 0.0 or not math.isfinite(tau):
        raise ValueError("tau must be finite and > 0")
    xs = [_finite_or_neg_inf(v) for v in values]
    if not xs:
        return []
    m = max(xs)
    if m == NEG_INF:
        return [0.0 for _ in xs]
    exps = [0.0 if x == NEG_INF else math.exp((x - m) / tau) for x in xs]
    denom = math.fsum(exps)
    return [v / denom for v in exps]


def max_plus_matvec(matrix: Sequence[Sequence[float]],
                    vector: Sequence[float]) -> tuple[list[float], list[int]]:
    """Compute y_i=max_j(A_ij+x_j); ties deterministically choose first j."""
    width = len(vector)
    outputs: list[float] = []
    argmax: list[int] = []
    for row_index, row in enumerate(matrix):
        if len(row) != width:
            raise ValueError(f"row {row_index} has width {len(row)}, expected {width}")
        if width == 0:
            outputs.append(NEG_INF)
            argmax.append(-1)
            continue
        candidates = [tropical_mul(a, x) for a, x in zip(row, vector)]
        best = max(candidates)
        outputs.append(best)
        argmax.append(candidates.index(best))
    return outputs, argmax
