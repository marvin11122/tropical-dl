"""Minimal typed graph IR for backend-independent tropical execution plans."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math

class Op(str, Enum):
    INPUT = "input"
    MAX_PLUS = "max_plus"
    LOGSUMEXP = "logsumexp"

@dataclass(frozen=True)
class Node:
    name: str
    op: Op
    inputs: tuple[str, ...] = ()
    shape: tuple[int, ...] | None = None
    tau: float = 0.0

@dataclass(frozen=True)
class ExecutionPlan:
    nodes: tuple[Node, ...]
    outputs: tuple[str, ...]
    backend: str

class Graph:
    def __init__(self):
        self._nodes: dict[str, Node] = {}

    def add(self, node: Node) -> None:
        if not node.name or node.name in self._nodes:
            raise ValueError(f"empty or duplicate node name: {node.name!r}")
        if node.op is Op.INPUT and node.inputs:
            raise ValueError("input nodes cannot have dependencies")
        if node.op is Op.MAX_PLUS and len(node.inputs) != 2:
            raise ValueError("max_plus requires matrix and vector inputs")
        if node.op is Op.LOGSUMEXP and len(node.inputs) != 1:
            raise ValueError("logsumexp requires exactly one sequence input")
        if not math.isfinite(node.tau) or node.tau < 0:
            raise ValueError("tau must be finite and >= 0")
        if node.op is Op.LOGSUMEXP and node.tau <= 0:
            raise ValueError("logsumexp nodes require tau > 0")
        if node.shape is not None and any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in node.shape):
            raise ValueError("shape dimensions must be non-negative integers")
        self._nodes[node.name] = node

    def compile(self, outputs: tuple[str, ...], backend: str = "reference") -> ExecutionPlan:
        if not outputs:
            raise ValueError("at least one graph output is required")
        if backend not in {"reference", "cuda", "triton"}:
            raise ValueError(f"unsupported backend: {backend}")
        ordered, visiting, visited = [], set(), set()
        def visit(name: str):
            if name in visiting:
                raise ValueError(f"cycle detected at {name}")
            if name in visited:
                return
            if name not in self._nodes:
                raise ValueError(f"unknown dependency: {name}")
            visiting.add(name)
            node = self._nodes[name]
            for dependency in node.inputs:
                visit(dependency)
            visiting.remove(name)
            visited.add(name)
            ordered.append(node)
        for output in outputs:
            visit(output)
        return ExecutionPlan(tuple(ordered), outputs, backend)
