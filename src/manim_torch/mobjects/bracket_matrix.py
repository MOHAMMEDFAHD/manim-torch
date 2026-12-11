"""A matrix written the way it is on paper: numbers between brackets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from manim import (
    DOWN,
    RIGHT,
    Animation,
    AnimationGroup,
    Line,
    SurroundingRectangle,
    Text,
    Transform,
    VGroup,
)

from manim_torch.core.format import fmt
from manim_torch.theme import Theme, get_theme

__all__ = ["BracketMatrix"]


def _as_matrix(values: torch.Tensor) -> torch.Tensor:
    """A 1-D tensor becomes a column; a 2-D tensor stays as it is."""
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"values must be a torch.Tensor, got {type(values).__name__}")
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.numel() == 0:
        raise ValueError(
            f"values must be a non-empty vector or matrix, got shape {tuple(values.shape)}"
        )
    if values.is_complex():
        raise ValueError("complex matrices are not supported")
    return values.detach().cpu()


class BracketMatrix(VGroup):
    """A matrix of numbers between square brackets, each written by ``fmt``.

    Unlike :class:`~manim_torch.TensorGrid`, which draws a tensor as cells in
    memory, this is the matrix of a maths textbook: rows and columns of
    numbers with brackets on both sides. A 1-D tensor is drawn as a column.

    Args:
        values: The tensor to draw. Its values are read once, here.
        color: Colour of the numbers; defaults to the theme's text colour.
        digits: Significant digits for :func:`~manim_torch.core.format.fmt`.
        column_gap: Space between the widest numbers of two columns.
        row_height: Distance from one row to the next.
        font_size: Size of the numbers; defaults to the theme's size.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        TypeError: If ``values`` is not a ``torch.Tensor``.
        ValueError: If it is empty, complex, or has more than two dimensions.

    Example:
        >>> m = BracketMatrix(torch.tensor([[1.0, -0.5], [0.25, 2.0]]))
        >>> m.shape, m.text(0, 1), m.text(1, 0)
        ((2, 2), '-0.5', '0.25')
    """

    def __init__(
        self,
        values: torch.Tensor,
        color: str | None = None,
        digits: int = 3,
        column_gap: float = 0.5,
        row_height: float = 0.75,
        font_size: float | None = None,
        theme: Theme | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.theme = theme or get_theme()
        self._color = color or self.theme.text_color
        self.digits = digits
        self._font_size = font_size or self.theme.font_size
        matrix = _as_matrix(values)
        self._shape: tuple[int, int] = (matrix.shape[0], matrix.shape[1])
        self._texts = [[fmt(v + 0.0, digits) for v in row] for row in matrix.tolist()]
        labels = [[self._label(text) for text in row] for row in self._texts]
        width = max(label.width for row in labels for label in row) + column_gap
        rows, cols = self.shape
        for i, row in enumerate(labels):
            for j, label in enumerate(row):
                label.move_to(
                    RIGHT * (j - (cols - 1) / 2) * width + DOWN * (i - (rows - 1) / 2) * row_height
                )
        self.cells = VGroup(*(label for row in labels for label in row))
        self.brackets = self._brackets(rows * row_height)
        self.add(self.cells, self.brackets)

    @property
    def shape(self) -> tuple[int, int]:
        """Rows and columns, as drawn. A vector is ``(n, 1)``."""
        return self._shape

    def _label(self, text: str) -> Text:
        return Text(text, font=self.theme.font, font_size=self._font_size, color=self._color)

    def _brackets(self, height: float) -> VGroup:
        left = self.cells.get_left()[0] - 0.25
        right = self.cells.get_right()[0] + 0.25
        mid = self.cells.get_center()[1]
        top, bottom = mid + height / 2, mid - height / 2
        brackets = VGroup()
        for x, d in ((left, 1), (right, -1)):
            upper, lower = (x, top, 0.0), (x, bottom, 0.0)
            brackets.add(
                Line(upper, lower, color=self.theme.stroke_color),
                Line(upper, (x + 0.15 * d, top, 0.0), color=self.theme.stroke_color),
                Line(lower, (x + 0.15 * d, bottom, 0.0), color=self.theme.stroke_color),
            )
        return brackets

    def _check(self, i: int, j: int) -> None:
        rows, cols = self.shape
        if not (0 <= i < rows and 0 <= j < cols):
            raise IndexError(f"({i}, {j}) is outside a {rows} x {cols} matrix")

    def cell(self, i: int, j: int = 0) -> Text:
        """The number in row ``i``, column ``j``.

        Raises:
            IndexError: If ``(i, j)`` is outside the matrix.
        """
        self._check(i, j)
        label = self.cells[i * self.shape[1] + j]
        assert isinstance(label, Text)
        return label

    def text(self, i: int, j: int = 0) -> str:
        """The text shown in row ``i``, column ``j``, as ``fmt`` wrote it.

        Raises:
            IndexError: If ``(i, j)`` is outside the matrix.
        """
        self._check(i, j)
        return self._texts[i][j]

    def row(self, i: int) -> VGroup:
        """The numbers of row ``i``, left to right."""
        return VGroup(*(self.cell(i, j) for j in range(self.shape[1])))

    def column(self, j: int) -> VGroup:
        """The numbers of column ``j``, top to bottom."""
        return VGroup(*(self.cell(i, j) for i in range(self.shape[0])))

    def boxes(
        self, mask: Sequence[Sequence[bool]] | torch.Tensor, color: str | None = None
    ) -> VGroup:
        """A rectangle around every cell where ``mask`` is true.

        Use it to mark the cells that fail a check, or the ones the narration
        is about. Colour defaults to the theme's error colour.

        Raises:
            ValueError: If ``mask`` doesn't have the matrix's shape.

        Example:
            >>> m = BracketMatrix(torch.eye(2))
            >>> len(m.boxes([[False, True], [True, False]]))
            2
        """
        grid = torch.as_tensor(mask, dtype=torch.bool)
        if grid.ndim == 1:
            grid = grid[:, None]
        if tuple(grid.shape) != self.shape:
            raise ValueError(f"mask has shape {tuple(grid.shape)}, the matrix {self.shape}")
        color = color or self.theme.error_color
        return VGroup(
            *(
                SurroundingRectangle(self.cell(i, j), color=color, buff=0.08)
                for i, j in grid.nonzero().tolist()
            )
        )

    def update_values(self, values: torch.Tensor, color: str | None = None) -> Animation:
        """Change every number to the matching one in ``values``, in place.

        The brackets and positions stay; only the numbers change.

        Raises:
            ValueError: If ``values`` doesn't have the matrix's shape.

        Example:
            >>> m = BracketMatrix(torch.zeros(2, 2))
            >>> _ = m.update_values(torch.ones(2, 2))
            >>> m.text(1, 1)
            '1'
        """
        matrix = _as_matrix(values)
        if tuple(matrix.shape) != self.shape:
            raise ValueError(f"values have shape {tuple(matrix.shape)}, the matrix {self.shape}")
        if color is not None:
            self._color = color
        self._texts = [[fmt(v + 0.0, self.digits) for v in row] for row in matrix.tolist()]
        moves = []
        for k, old in enumerate(self.cells):
            i, j = divmod(k, self.shape[1])
            new = self._label(self._texts[i][j]).move_to(old)
            moves.append(Transform(old, new))
        return AnimationGroup(*moves)
