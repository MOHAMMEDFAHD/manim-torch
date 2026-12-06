"""A small network drawn as circles and lines, with the values PyTorch computed."""

from __future__ import annotations

from typing import Any

import torch
from manim import (
    RIGHT,
    Animation,
    AnimationGroup,
    Circle,
    Line,
    ShowPassingFlash,
    Succession,
    Text,
    VGroup,
)
from torch import nn

from manim_torch.core.format import fmt
from manim_torch.core.mlp import MLPTrace, mlp_trace
from manim_torch.theme import Theme, get_theme

__all__ = ["MLPDiagram"]

MAX_NEURONS = 8
RADIUS = 0.42


class MLPDiagram(VGroup):
    """Draw a small network, run one example through it, and show what flows.

    Each neuron is a circle. Each weight is a line whose thickness follows
    ``|w|`` and whose colour shows its sign (the theme's forward colour for
    positive, its error colour for negative). Every number comes from
    :func:`~manim_torch.core.mlp.mlp_trace`, so from PyTorch.

    Layer ``0`` is the input; layer ``k`` is the output of linear layer
    ``k - 1``. A neuron's value is ``x`` for the input, the activation ``a``
    for a hidden layer and the logit ``z`` for the output layer.

    Args:
        model: An ``nn.Sequential`` of ``nn.Linear`` layers, each optionally
            followed by ``nn.Tanh``, ``nn.ReLU`` or ``nn.Sigmoid``.
        x: One input, shape ``(in_features,)``.
        target: The correct class, used for the cross-entropy loss.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        layer_gap: Distance between layers.
        neuron_gap: Distance between neurons in a layer.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        ValueError: If a layer has more than 8 neurons (too many to read),
            or as :func:`~manim_torch.core.mlp.mlp_trace` does.

    Example:
        >>> torch.manual_seed(0)  # doctest: +ELLIPSIS
        <torch._C.Generator object at ...>
        >>> model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 3))
        >>> net = MLPDiagram(model, torch.tensor([1.0, 0.0, -1.0]), target=2)
        >>> [len(layer) for layer in net.neurons], [len(edges) for edges in net.edges]
        ([3, 5, 3], [15, 15])
    """

    def __init__(
        self,
        model: nn.Module,
        x: torch.Tensor,
        target: int,
        theme: Theme | None = None,
        layer_gap: float = 2.4,
        neuron_gap: float = 1.05,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.theme = theme or get_theme()
        self.trace: MLPTrace = mlp_trace(model, x, target)
        sizes = self.trace.sizes
        if max(sizes) > MAX_NEURONS:
            raise ValueError(
                f"a layer has {max(sizes)} neurons; MLPDiagram draws at most {MAX_NEURONS} "
                "per layer so every number stays readable"
            )

        self.neurons: list[VGroup] = []
        """One group of circles per layer, input first."""
        for k, size in enumerate(sizes):
            column = VGroup()
            for i in range(size):
                circle = Circle(
                    radius=RADIUS,
                    stroke_color=self.theme.stroke_color,
                    stroke_width=2,
                    fill_color=self.theme.background_color,
                    fill_opacity=1,
                )
                x_pos = (k - (len(sizes) - 1) / 2) * layer_gap
                y_pos = ((size - 1) / 2 - i) * neuron_gap
                column.add(circle.move_to((x_pos, y_pos, 0.0)))
            self.neurons.append(column)

        # All weights share one scale, so thick means big anywhere in the network.
        self._weight_scale = max(float(layer.weight.abs().max()) for layer in self.trace.layers)
        self.edges: list[VGroup] = [self.weight_edges(k) for k in range(len(sizes) - 1)]
        """One group of lines per linear layer; line ``i * n_in + j`` is weight ``W[i, j]``."""

        layer_values = [self.trace.x, *(layer.a for layer in self.trace.layers[:-1])]
        layer_values.append(self.trace.layers[-1].z)
        self.values = self._labels(layer_values, self.theme.text_color)
        """Per layer, the value in each neuron. Hidden until shown."""
        self.deltas = self._labels(
            [torch.zeros(0), *(layer.delta for layer in self.trace.layers)],
            self.theme.gradient_color,
        )
        """Per layer, ``δ = ∂L/∂z`` in each neuron (empty for the input). Hidden until shown."""
        self.probs = VGroup(
            *(
                Text(
                    f"p = {fmt(p, self.theme.digits)}",
                    font=self.theme.font,
                    font_size=self.theme.label_size,
                    color=self.theme.text_color,
                ).next_to(circle, RIGHT, buff=0.2)
                for p, circle in zip(self.trace.probs, self.neurons[-1], strict=True)
            )
        )
        """``softmax`` of the output, next to each output neuron. Hidden until shown."""

        # The labels are part of the drawing from the start, so they move and
        # scale with it, but invisible until an animation shows them.
        labels = [*self.values, *self.deltas, self.probs]
        for group in labels:
            group.set_opacity(0)
        self.add(*self.edges, *self.neurons, *labels)

    @staticmethod
    def show_labels(*groups: VGroup, run_time: float = 0.6) -> Animation:
        """Fade labels in, such as ``net.values[1]`` or ``net.probs``."""
        return AnimationGroup(
            *(g.animate.set_opacity(1).build() for g in groups), run_time=run_time
        )

    @staticmethod
    def hide_labels(*groups: VGroup, run_time: float = 0.6) -> Animation:
        """Fade labels out; they stay in the drawing, invisible."""
        return AnimationGroup(
            *(g.animate.set_opacity(0).build() for g in groups), run_time=run_time
        )

    def _edges(self, k: int, values: torch.Tensor, biggest: float, color: str | None) -> VGroup:
        # Lines from layer k to layer k + 1, width by |value| / biggest. With no
        # colour given, the sign picks it: forward colour for +, error colour for -.
        lines = VGroup()
        for i, head in enumerate(self.neurons[k + 1]):
            for j, tail in enumerate(self.neurons[k]):
                v = float(values[i, j])
                if color is not None:
                    stroke = color
                else:
                    stroke = self.theme.forward_color if v >= 0 else self.theme.error_color
                width = 0.6 + 5.0 * abs(v) / biggest if biggest > 0 else 0.6
                lines.add(
                    Line(
                        tail.get_center(),
                        head.get_center(),
                        buff=RADIUS,
                        stroke_color=stroke,
                        stroke_width=width,
                        stroke_opacity=0.85,
                    )
                )
        return lines

    def _labels(self, per_layer: list[torch.Tensor], color: str) -> list[VGroup]:
        groups = []
        for k, values in enumerate(per_layer):
            group = VGroup(
                *(
                    Text(
                        fmt(v, self.theme.digits),
                        font=self.theme.font,
                        font_size=self.theme.label_size,
                        color=color,
                    )
                    for v in values
                )
            )
            groups.append(group)
            for label, circle in zip(group, self.neurons[k] if len(group) else [], strict=False):
                label.move_to(circle)
        widest = max((label.width for group in groups for label in group), default=0)
        if widest > 2 * RADIUS * 0.85:
            factor = 2 * RADIUS * 0.85 / widest
            for group in groups:
                for label in group:
                    label.scale(factor)
        return groups

    def edge(self, k: int, i: int, j: int) -> Line:
        """The line for ``W[i, j]`` of linear layer ``k``: from neuron ``j`` to neuron ``i``."""
        line = self.edges[k][i * len(self.neurons[k]) + j]
        assert isinstance(line, Line)
        return line

    def gradient_edges(self, k: int) -> VGroup:
        """Lines for linear layer ``k`` drawn by ``|∂L/∂W|`` in the gradient colour.

        The thickest line is the largest gradient in this layer. Use with
        ``Transform(net.edges[k], net.gradient_edges(k))`` to show which
        weights the loss pushes on hardest.
        """
        grad = self.trace.layers[k].weight_grad
        return self._edges(k, grad, float(grad.abs().max()), self.theme.gradient_color)

    def weight_edges(self, k: int) -> VGroup:
        """Lines for linear layer ``k`` drawn by the weights, as the diagram first shows them."""
        return self._edges(k, self.trace.layers[k].weight, self._weight_scale, None)

    def _flash(self, k: int, backward: bool, color: str) -> list[Animation]:
        flashes: list[Animation] = []
        for line in self.edges[k]:
            start, end = line.get_start(), line.get_end()
            path = Line(end, start) if backward else Line(start, end)
            path.set_stroke(color=color, width=4)
            flashes.append(ShowPassingFlash(path, time_width=0.6))
        return flashes

    def forward_animation(self, run_time_per_layer: float = 1.2) -> Animation:
        """Return the input appearing, each layer lighting up in turn, then the probabilities."""
        half = run_time_per_layer / 2
        steps: list[Animation] = [self.show_labels(self.values[0], run_time=half)]
        for k in range(len(self.edges)):
            steps.append(
                AnimationGroup(
                    *self._flash(k, backward=False, color=self.theme.forward_color),
                    run_time=run_time_per_layer,
                )
            )
            steps.append(self.show_labels(self.values[k + 1], run_time=half))
        steps.append(self.show_labels(self.probs, run_time=half))
        return Succession(*steps)

    def backward_animation(self, run_time_per_layer: float = 1.2) -> Animation:
        """Return δ replacing the values, from the output back to the first hidden layer.

        Each step sends the signal back along one layer's lines, in the
        gradient colour, and swaps that layer's values for its ``δ``.
        """
        last = len(self.neurons) - 1
        half = run_time_per_layer / 2
        steps: list[Animation] = [
            AnimationGroup(
                self.hide_labels(self.values[last]),
                self.show_labels(self.deltas[last]),
                run_time=half,
            )
        ]
        for k in range(last - 1, 0, -1):
            steps.append(
                AnimationGroup(
                    *self._flash(k, backward=True, color=self.theme.gradient_color),
                    run_time=run_time_per_layer,
                )
            )
            steps.append(
                AnimationGroup(
                    self.hide_labels(self.values[k]),
                    self.show_labels(self.deltas[k]),
                    run_time=half,
                )
            )
        return Succession(*steps)
