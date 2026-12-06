"""Where to draw each node of a computation graph.

Nodes go in columns from left to right: inputs in the first column, and
every other node one column to the right of its furthest input. Within a
column, nodes are ordered by the average height of their inputs, which keeps
edges from crossing where it can. The result never depends on chance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from manim_torch.core.recorder import Graph

__all__ = ["GraphLayout", "graph_layout", "layered_layout"]


@dataclass(frozen=True)
class GraphLayout:
    """Column, row and position of every node."""

    column: dict[int, int]
    """Which column each node is in; inputs are in column 0."""
    row: dict[int, int]
    """Each node's place in its column, from the top."""
    position: dict[int, tuple[float, float]]
    """``(x, y)`` of each node, with the columns centred on y = 0."""


def layered_layout(
    nodes: Sequence[int],
    edges: Sequence[tuple[int, int]],
    x_gap: float = 2.2,
    y_gap: float = 1.3,
) -> GraphLayout:
    """Lay out a directed acyclic graph in columns.

    Args:
        nodes: Node ids, in any order.
        edges: ``(from, to)`` pairs.
        x_gap: Distance between columns.
        y_gap: Distance between rows.

    Raises:
        ValueError: If an edge names an unknown node, or the graph has a cycle.

    Example:
        >>> layout = layered_layout([0, 1, 2], [(0, 2), (1, 2)])
        >>> layout.column
        {0: 0, 1: 0, 2: 1}
    """
    ids = list(nodes)
    known = set(ids)
    parents: dict[int, list[int]] = {n: [] for n in ids}
    for a, b in edges:
        if a not in known or b not in known:
            raise ValueError(f"edge {(a, b)} names a node that isn't in the graph")
        parents[b].append(a)

    # Kahn's algorithm: place a node once all its inputs are placed. A loop,
    # not recursion, so long chains don't hit Python's recursion limit.
    children: dict[int, list[int]] = {n: [] for n in ids}
    waiting = {n: len(parents[n]) for n in ids}
    for a, b in edges:
        children[a].append(b)
    ready = [n for n in ids if waiting[n] == 0]
    column: dict[int, int] = {}
    while ready:
        n = ready.pop(0)
        column[n] = 1 + max((column[p] for p in parents[n]), default=-1)
        for child in children[n]:
            waiting[child] -= 1
            if waiting[child] == 0:
                ready.append(child)
    if len(column) != len(ids):
        raise ValueError("the graph has a cycle, so it can't be laid out in columns")

    columns: dict[int, list[int]] = {}
    for n in ids:
        columns.setdefault(column[n], []).append(n)
    row = {n: k for members in columns.values() for k, n in enumerate(members)}
    # Two passes of ordering each column by the mean row of its inputs.
    for _ in range(2):
        for c in sorted(columns)[1:]:
            members = columns[c]
            members.sort(
                key=lambda n: (
                    sum(row[p] for p in parents[n]) / len(parents[n]) if parents[n] else 0.0,
                    ids.index(n),
                )
            )
            for k, n in enumerate(members):
                row[n] = k

    position = {}
    for c, members in columns.items():
        top = (len(members) - 1) / 2
        for n in members:
            position[n] = (c * x_gap, (top - row[n]) * y_gap)
    return GraphLayout(column=column, row=row, position=position)


def graph_layout(graph: Graph, x_gap: float = 2.2, y_gap: float = 1.3) -> GraphLayout:
    """Lay out a recorded :class:`~manim_torch.core.recorder.Graph` in columns."""
    return layered_layout([n.id for n in graph], graph.edges, x_gap=x_gap, y_gap=y_gap)
