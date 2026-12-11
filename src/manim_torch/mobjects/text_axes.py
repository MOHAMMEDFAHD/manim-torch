"""Axes whose tick labels are plain text, so they render without LaTeX."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from manim import DOWN, LEFT, Axes, Line, Text, VGroup

from manim_torch.core.format import fmt
from manim_torch.theme import Theme, get_theme

__all__ = ["TextAxes"]

Labels = Mapping[float, str] | Sequence[float] | None


def _label_items(labels: Labels) -> list[tuple[float, str]]:
    """Turn a mapping or a list of values into (value, text) pairs."""
    if labels is None:
        return []
    if isinstance(labels, Mapping):
        return [(float(v), str(text)) for v, text in labels.items()]
    return [(float(v), fmt(float(v) + 0.0)) for v in labels]


class TextAxes(Axes):
    """Two axes with tick labels written as plain text.

    Manim's own number labels are typeset with LaTeX. These are
    :class:`manim.Text`, so a scene that uses them needs no LaTeX install,
    and a label can be any string, such as ``"π/2"``.

    Labels sit along the axis lines, wherever the axes cross. Each one gets a
    short tick.

    Args:
        x_range: ``(start, end)`` of the horizontal axis.
        y_range: ``(start, end)`` of the vertical axis.
        x_labels: Either a mapping from value to text, such as
            ``{3.14159: "π"}``, or a list of values, each written with
            :func:`~manim_torch.core.format.fmt`.
        y_labels: The same, for the vertical axis.
        x_length: Width of the horizontal axis in scene units.
        y_length: Height of the vertical axis in scene units.
        font_size: Size of the labels; defaults to the theme's size minus 6.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.Axes`.

    Raises:
        ValueError: If a range is empty, or a label lies outside its range.

    Example:
        >>> axes = TextAxes((0, 3.14159), (0, 1.2), x_labels={0: "0", 3.14159: "π"}, y_labels=[1])
        >>> axes.label_texts("x"), axes.label_texts("y")
        (['0', 'π'], ['1'])
    """

    def __init__(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        x_labels: Labels = None,
        y_labels: Labels = None,
        x_length: float = 6.0,
        y_length: float = 4.0,
        font_size: float | None = None,
        theme: Theme | None = None,
        **kwargs: Any,
    ) -> None:
        self.theme = theme or get_theme()
        for name, (start, end) in (("x_range", x_range), ("y_range", y_range)):
            if not end > start:
                raise ValueError(
                    f"{name} must go from a smaller to a larger value, got {(start, end)}"
                )
        axis_config = {"color": self.theme.stroke_color, "include_ticks": False}
        axis_config.update(kwargs.pop("axis_config", {}))
        super().__init__(
            x_range=[x_range[0], x_range[1], x_range[1] - x_range[0]],
            y_range=[y_range[0], y_range[1], y_range[1] - y_range[0]],
            x_length=x_length,
            y_length=y_length,
            tips=kwargs.pop("tips", False),
            axis_config=axis_config,
            **kwargs,
        )
        size = font_size or self.theme.font_size - 6
        self._texts: dict[str, list[str]] = {"x": [], "y": []}
        self.x_labels = self._make_labels("x", _label_items(x_labels), x_range, size)
        self.y_labels = self._make_labels("y", _label_items(y_labels), y_range, size)
        self.add(self.x_labels, self.y_labels)

    def _make_labels(
        self, axis: str, items: list[tuple[float, str]], span: tuple[float, float], size: float
    ) -> VGroup:
        line = self.x_axis if axis == "x" else self.y_axis
        side = DOWN if axis == "x" else LEFT
        tick = 0.08 * (1 if axis == "x" else -1)
        group = VGroup()
        for value, text in items:
            if not span[0] <= value <= span[1]:
                raise ValueError(f"{axis} label {text!r} at {value} is outside {span}")
            spot = line.n2p(value)
            offset = np.array([0.0, tick, 0.0] if axis == "x" else [tick, 0.0, 0.0])
            mark = Line(spot + offset, spot - offset, color=self.theme.stroke_color)
            label = Text(text, font=self.theme.font, font_size=size, color=self.theme.text_color)
            group.add(VGroup(mark, label.next_to(spot, side, buff=0.15)))
            self._texts[axis].append(text)
        return group

    def label_texts(self, axis: str) -> list[str]:
        """The label strings on one axis, ``"x"`` or ``"y"``, in the order given.

        Raises:
            ValueError: If ``axis`` is not ``"x"`` or ``"y"``.
        """
        if axis not in self._texts:
            raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
        return list(self._texts[axis])
