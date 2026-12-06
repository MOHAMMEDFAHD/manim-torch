"""A drawing of a recorded computation: one box per tensor, one arrow per input."""

from __future__ import annotations

import math
from typing import Any

import torch
from manim import (
    DOWN,
    ORIGIN,
    UP,
    Animation,
    AnimationGroup,
    ArcBetweenPoints,
    Arrow,
    CurvedArrow,
    Dot,
    Line,
    Mobject,
    RoundedRectangle,
    Succession,
    Text,
    TipableVMobject,
    UpdateFromAlphaFunc,
    VGroup,
    VMobject,
    Wait,
)

from manim_torch.core.format import fmt
from manim_torch.core.graph_layout import graph_layout
from manim_torch.core.recorder import Graph, Node
from manim_torch.theme import Theme, get_theme

__all__ = ["CompGraph", "GraphBox"]

BOX_WIDTH = 1.5
BOX_HEIGHT = 0.9
ROW_GAP = 1.7  # room under each box for its gradient label
TIP_LENGTH = 0.18


def _value_text(value: torch.Tensor, digits: int) -> str:
    # One number is shown as itself; anything bigger by its shape.
    if value.numel() == 1:
        return fmt(value, digits)
    return "shape " + str(tuple(value.shape))


def _travel(dot: Dot, path: VMobject) -> Animation:
    # Move a dot along a path. The dot is hidden before it starts and after it
    # arrives, so dots waiting for a later step don't show early.
    def update(mob: Mobject, alpha: float) -> None:
        mob.move_to(path.point_from_proportion(alpha))
        mob.set_opacity(1 if 0 < alpha < 1 else 0)

    update(dot, 0)
    return UpdateFromAlphaFunc(dot, update, remover=True)


class GraphBox(VGroup):
    """One node of a :class:`CompGraph`: a box with the node's name and value.

    Attributes:
        node: The recorded node it shows.
        frame: The rounded box.
        label: The node's name, such as ``x`` or ``mul``.
        value: The node's value, written with :func:`~manim_torch.core.format.fmt`.
    """

    def __init__(self, node: Node, theme: Theme, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.node = node
        self.frame = RoundedRectangle(
            width=BOX_WIDTH,
            height=BOX_HEIGHT,
            corner_radius=0.12,
            stroke_color=theme.stroke_color,
            stroke_width=2,
            fill_color=theme.forward_color,
            fill_opacity=theme.fill_opacity if node.is_leaf else 0,
        )
        self.label = Text(
            node.name, font=theme.font, font_size=theme.label_size, color=theme.muted_text_color
        )
        self.value = Text(
            _value_text(node.value, theme.digits),
            font=theme.font,
            font_size=theme.font_size,
            color=theme.text_color,
        )
        for text in (self.label, self.value):
            if text.width > BOX_WIDTH * 0.85:
                text.scale_to_fit_width(BOX_WIDTH * 0.85)
        self.label.move_to(self.frame.get_center() + UP * BOX_HEIGHT * 0.2)
        self.value.move_to(self.frame.get_center() + DOWN * BOX_HEIGHT * 0.18)
        self.add(self.frame, self.label, self.value)


class CompGraph(VGroup):
    """Draw a recorded computation as boxes joined by arrows.

    Leaves sit in the left column and each operation sits one column right of
    its furthest input, so every arrow points right, the way the forward pass
    runs. An arrow that skips columns arches over the boxes in between. The
    values in the boxes are the ones PyTorch computed.

    Args:
        graph: A graph from :class:`~manim_torch.core.recorder.OpRecorder`.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        ValueError: If the graph is empty.

    Example:
        >>> from manim_torch.core.recorder import OpRecorder
        >>> x = torch.tensor(2.0, requires_grad=True)
        >>> w = torch.tensor(3.0, requires_grad=True)
        >>> with OpRecorder(names={"x": x, "w": w}) as rec:
        ...     y = torch.sin(x * w) + x
        >>> drawing = CompGraph(rec.graph)
        >>> [box.label.text for box in drawing.boxes.values()]
        ['x', 'w', 'mul', 'sin', 'add']
        >>> len(drawing.arrows)
        5
    """

    def __init__(self, graph: Graph, theme: Theme | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if len(graph) == 0:
            raise ValueError("the graph is empty; record at least one operation")
        self.theme = theme or get_theme()
        self.graph = graph
        self.layout = graph_layout(graph, y_gap=ROW_GAP)
        self.boxes: dict[int, GraphBox] = {}
        """One box per node, by node id."""
        self.arrows: dict[tuple[int, int], TipableVMobject] = {}
        """One arrow per edge, keyed by ``(input id, node id)``."""

        for node in graph:
            box = GraphBox(node, self.theme)
            x, y = self.layout.position[node.id]
            box.move_to((x, y, 0.0))
            self.boxes[node.id] = box
        self._paths: dict[tuple[int, int], VMobject] = {}
        for edge in graph.edges:
            self.arrows[edge], self._paths[edge] = self._arrow_for(*edge)
        # The paths the dots travel along are hidden parts of the drawing, so
        # they move and scale with it.
        hidden_paths = VGroup(*self._paths.values()).set_stroke(opacity=0)
        self.add(hidden_paths, *self.arrows.values(), *self.boxes.values())
        self.move_to(ORIGIN)

    def _arrow_for(self, start: int, end: int) -> tuple[TipableVMobject, VMobject]:
        # Returns the arrow and the bare path the tokens travel along.
        source, target = self.boxes[start].frame, self.boxes[end].frame
        color = self.theme.stroke_color
        skipped = [
            box.frame
            for node, box in self.boxes.items()
            if self.layout.column[start] < self.layout.column[node] < self.layout.column[end]
        ]
        if not skipped:
            straight = Arrow(
                source.get_right(),
                target.get_left(),
                buff=0.08,
                stroke_width=3,
                color=color,
                tip_length=TIP_LENGTH,
                max_tip_length_to_length_ratio=0.5,
            )
            return straight, Line(straight.get_start(), straight.get_end())
        # Leave from the top of the source, land on the top of the target, and
        # bend just enough to clear the highest box in between.
        a = source.get_top() + UP * 0.05
        b = target.get_top() + UP * 0.05
        clearance = max(f.get_top()[1] for f in skipped) + 0.3
        half = float(math.dist(a[:2], b[:2])) / 2
        sagitta = max(clearance - (a[1] + b[1]) / 2, 0.3)
        angle = -4 * math.atan(sagitta / half)
        curved = CurvedArrow(a, b, angle=angle, stroke_width=3, color=color, tip_length=TIP_LENGTH)
        return curved, ArcBetweenPoints(a, b, angle=angle)

    def box(self, key: int | str) -> GraphBox:
        """Return the box for a node id or a node name.

        Raises:
            KeyError: If no node has that id or name.
        """
        if isinstance(key, int):
            return self.boxes[key]
        for box in self.boxes.values():
            if box.node.name == key:
                return box
        raise KeyError(f"no node is called {key!r}")

    def forward_tokens(self, run_time_per_step: float = 0.8) -> Animation:
        """Return dots that travel along every arrow, one column at a time.

        The dots move left to right in the forward colour: first into the
        second column, then into the third, and so on.
        """
        return self._tokens(
            backward=False, color=self.theme.forward_color, run_time=run_time_per_step
        )

    def backward_tokens(self, run_time_per_step: float = 0.8) -> Animation:
        """Return dots that travel back along every arrow, right to left.

        This is the order backpropagation visits the graph. The dots use the
        gradient colour.
        """
        return self._tokens(
            backward=True, color=self.theme.gradient_color, run_time=run_time_per_step
        )

    def grad_label(self, key: int | str) -> Text:
        """Return the gradient of a node as text, placed under its box.

        Call :meth:`~manim_torch.core.recorder.Graph.backward` on the graph first.

        Raises:
            ValueError: If the node has no gradient.
        """
        box = self.box(key)
        grad = box.node.grad
        if grad is None:
            raise ValueError(
                f"{box.node.name!r} has no gradient; call graph.backward(output) first, "
                "and check that the output depends on this node"
            )
        label = Text(
            "grad " + _value_text(grad, self.theme.digits),
            font=self.theme.font,
            font_size=self.theme.label_size,
            color=self.theme.gradient_color,
        )
        scale = box.frame.width / BOX_WIDTH  # follow the drawing if it was scaled
        return label.scale(scale).next_to(box.frame, DOWN, buff=0.12 * scale)

    def _tokens(self, backward: bool, color: str, run_time: float) -> Animation:
        columns = sorted({self.layout.column[end] for _, end in self.graph.edges})
        if backward:
            columns.reverse()
        steps = []
        for column in columns:
            moves = []
            for (_, end), edge_path in self._paths.items():
                if self.layout.column[end] != column:
                    continue
                path = edge_path.copy()
                if backward:
                    path.reverse_points()
                moves.append(_travel(Dot(radius=0.07, color=color), path))
            steps.append(AnimationGroup(*moves, run_time=run_time))
        if not steps:
            return Wait(0.5)
        return Succession(*steps)
