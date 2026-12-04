"""Minimal typed graph IR for backend-independent tropical execution plans."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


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
        if node.op is not Op.INPUT and not node.inputs:
            raise ValueError(f"{node.op.value} requires at least one input")
        if node.tau < 0:
            raise ValueError("tau must be >= 0")
        self._nodes[node.name] = node

    def compile(self, outputs: tuple[str, ...], backend: str = "reference") -> ExecutionPlan:
        if backend not in {"reference", "cuda", "triton"}:
            raise ValueError(f"unsupported backend: {backend}")
        ordered: list[Node] = []
        visiting: set[str] = set()
        visited: set[str] = set()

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
