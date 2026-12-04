"""Tropical-DL reference core: the semantic oracle for optimized backends."""
from .algebra import NEG_INF, logsumexp, max_plus_matvec, tropical_add, tropical_mul
from .nn import TropicalLinear
from .runtime import execute
__all__ = ["NEG_INF","logsumexp","max_plus_matvec","tropical_add","tropical_mul","TropicalLinear","execute"]
