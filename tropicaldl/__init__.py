"""Tropical-DL reference core.

The pure-Python implementation is the semantic oracle for optimized backends.
"""
from .algebra import NEG_INF, logsumexp, max_plus_matvec, tropical_add, tropical_mul
from .nn import TropicalLinear

__all__ = [
    "NEG_INF", "logsumexp", "max_plus_matvec",
    "tropical_add", "tropical_mul", "TropicalLinear",
]
