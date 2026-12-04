"""Deterministic pure-Python interpreter for Tropical-DL execution plans."""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from typing import Any
from .algebra import logsumexp, max_plus_matvec
from .ir import ExecutionPlan, Op

def _check_shape(name: str, value: Any, expected: tuple[int, ...] | None) -> None:
    if expected is None:
        return
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        actual = ()
    elif value and isinstance(value[0], Sequence) and not isinstance(value[0], (str, bytes)):
        actual = (len(value), len(value[0]))
    else:
        actual = (len(value),)
    if actual != expected:
        raise ValueError(f"node {name!r} expected shape {expected}, got {actual}")

def execute(plan: ExecutionPlan, feeds: Mapping[str, Any]) -> dict[str, Any]:
    """Run a reference plan. MAX_PLUS consumes matrix+vector; LOGSUMEXP consumes a sequence."""
    if plan.backend != "reference":
        raise NotImplementedError(f"{plan.backend!r} is a planned backend; only 'reference' executes today")
    values: dict[str, Any] = {}
    for node in plan.nodes:
        if node.op is Op.INPUT:
            if node.name not in feeds:
                raise ValueError(f"missing feed for input {node.name!r}")
            value = feeds[node.name]
        elif node.op is Op.MAX_PLUS:
            matrix_name, vector_name = node.inputs
            value, _ = max_plus_matvec(values[matrix_name], values[vector_name])
        elif node.op is Op.LOGSUMEXP:
            value = logsumexp(values[node.inputs[0]], tau=node.tau)
        else:
            raise ValueError(f"unsupported operation: {node.op!r}")
        _check_shape(node.name, value, node.shape)
        values[node.name] = value
    return {name: values[name] for name in plan.outputs}
