"""A tensor drawn as a grid of cells, one per element."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Animation,
    AnimationGroup,
    Arrow,
    Indicate,
    ManimColor,
    Rectangle,
    Text,
    Transform,
    VGroup,
    Wait,
    interpolate_color,
)

from manim_torch.core.format import fmt
from manim_torch.core.layout import GridLayout, grid_layout, normalize_index
from manim_torch.core.storage import storage_map
from manim_torch.mobjects._cells import cell_labels
from manim_torch.theme import Theme, get_theme

__all__ = ["TensorCell", "TensorGrid"]


class TensorCell(VGroup):
    """One element of a :class:`TensorGrid`: a square and, if shown, its value."""

    def __init__(self, index: tuple[int, ...], square: Rectangle, label: Text | None) -> None:
        super().__init__(square, *([label] if label is not None else []))
        self.index = index
        self.square = square
        self.label = label


class TensorGrid(VGroup):
    """Draw a tensor as cells laid out by :func:`manim_torch.core.layout.grid_layout`.

    The last dimension runs left to right and the one before it top to
    bottom. A third dimension becomes layers stacked up and to the right, and
    further dimensions become a row of such stacks. Only the front layer of a
    stack shows its numbers; the layers behind it show as cells. With
    ``layers="side_by_side"`` the layers sit in a row instead, so every
    number is visible. Above ``theme.max_cells``
    elements the numbers are dropped and the cells become a heat map, with a
    caption saying so.

    Args:
        tensor: The tensor to draw. Its values are read once, here.
        show_values: Write each value in its cell (ignored for heat maps).
        layers: ``"stacked"`` draws a third dimension as layers behind each
            other; ``"side_by_side"`` puts them in a row.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        TypeError: If ``tensor`` is not a ``torch.Tensor``.
        ValueError: If the tensor has no elements.

    Example:
        >>> grid = TensorGrid(torch.arange(6).reshape(2, 3))
        >>> grid.text(1, 2)
        '5'
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        show_values: bool = True,
        theme: Theme | None = None,
        layers: Literal["stacked", "side_by_side"] = "stacked",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"TensorGrid needs a torch.Tensor, got {type(tensor).__name__}; "
                "wrap the values with torch.tensor(...)"
            )
        if tensor.numel() == 0:
            raise ValueError(f"the tensor has shape {tuple(tensor.shape)} and no elements to draw")
        if layers not in ("stacked", "side_by_side"):
            raise ValueError(f'layers must be "stacked" or "side_by_side", got {layers!r}')
        self.theme = theme or get_theme()
        self.layers = layers
        self.tensor = tensor
        """The tensor as given, kept for its strides and storage (see ViewLink)."""
        self.values = tensor.detach().cpu().clone()
        """A copy of the values, read once; this is what the cells show."""
        self.layout: GridLayout = grid_layout(self.values.shape)
        self.is_heat_map = self.values.numel() > self.theme.max_cells
        self.show_values = show_values and not self.is_heat_map

        indices = [c.index for c in self.layout.cells]
        squares = [self._make_square(index) for index in indices]
        labels: list[Text | None] = (
            list(self._make_labels(indices, squares)) if self.show_values else [None] * len(squares)
        )
        self._cells: list[TensorCell] = []
        for index, square, label in zip(indices, squares, labels, strict=True):
            cell = TensorCell(index, square, label)
            # Deeper layers sit behind the front one. Numbers sit two levels
            # above their cell, so wires drawn at level 1 (ViewLink) pass
            # under them.
            cell.set_z_index(-self._depth(index))
            if label is not None:
                label.set_z_index(2 - self._depth(index))
            self._cells.append(cell)
        self.cells = VGroup(*self._cells)
        """All cells, in row-major order of the tensor's elements."""
        self.add(self.cells)
        self.caption: Text | None = None
        if self.is_heat_map:
            self.caption = Text(
                f"shape {tuple(self.values.shape)}: {self.values.numel()} values as a heat map",
                font=self.theme.font,
                font_size=self.theme.label_size,
                color=self.theme.text_color,
            ).next_to(self.cells, DOWN, buff=0.3)
            self.add(self.caption)
        self.move_to(np.zeros(3))

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the drawn tensor."""
        return self.layout.shape

    def cell(self, *index: int) -> TensorCell:
        """Return the cell of the element at ``index``; negative indices count from the end.

        Raises:
            ValueError: If the index has the wrong length or is out of range.
        """
        position = 0
        for i, n in zip(normalize_index(index, self.shape), self.shape, strict=True):
            position = position * n + i
        return self._cells[position]

    def text(self, *index: int) -> str:
        """Return the text shown for the element at ``index``, as :func:`fmt` writes it.

        This follows :meth:`update_values`, while a cell's ``label`` mobject
        keeps the text it was created with and is only reshaped.
        """
        return fmt(self.values[normalize_index(index, self.shape)], digits=self.theme.digits)

    def repeated_cells(self) -> list[TensorCell]:
        """Return the cells that read a storage cell an earlier cell already reads.

        After ``expand`` or broadcasting, a stride-0 dimension makes many
        elements read one storage cell. The first one, in row-major order, is
        the real value; the others are repeats. Films draw them as ghosts.

        Example:
            >>> grid = TensorGrid(torch.tensor([1, 2, 3]).expand(2, 3))
            >>> [cell.index for cell in grid.repeated_cells()]
            [(1, 0), (1, 1), (1, 2)]
        """
        seen: set[int] = set()
        repeats = []
        for cell, (_, address) in zip(self._cells, storage_map(self.tensor).addresses, strict=True):
            if address in seen:
                repeats.append(cell)
            seen.add(address)
        return repeats

    def axis_arrows(self) -> VGroup:
        """Return arrows along the last three dimensions, each labelled ``dim k``.

        Example:
            >>> len(TensorGrid(torch.zeros(2, 3)).axis_arrows())
            2
        """
        rank = len(self.shape)
        arrows = VGroup()
        if rank == 0:
            return arrows
        size = self.theme.cell_size
        front = VGroup(*(c for c in self._cells if _block(c.index) == 0))
        top_left = front.get_corner(UP + LEFT)
        bottom_left = front.get_corner(DOWN + LEFT)
        top_right = front.get_corner(UP + RIGHT)
        specs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = [
            (rank - 1, top_left + UP * 0.35, top_right + UP * 0.35, UP),
        ]
        if rank >= 2:
            specs.append((rank - 2, top_left + LEFT * 0.35, bottom_left + LEFT * 0.35, LEFT))
        if rank >= 3 and self.layers == "side_by_side":
            last = VGroup(*(c for c in self._cells if _block(c.index) == self.shape[-3] - 1))
            start = front.get_bottom() + DOWN * 0.35
            end = last.get_bottom() + DOWN * 0.35
            specs.append((rank - 3, start, end, DOWN))
        elif rank >= 3:
            dx, dy = self.theme.block_offset
            depth = (self.shape[-3] - 1) * np.array([dx, dy, 0.0]) + np.array(
                [size, size, 0.0]
            ) * 0.5
            start = top_right + UP * 0.35 + RIGHT * 0.15
            specs.append((rank - 3, start, start + depth, RIGHT))
        for dim, start, end, side in specs:
            arrow = Arrow(start, end, buff=0, stroke_width=3, color=self.theme.stroke_color)
            label = Text(
                f"dim {dim}",
                font=self.theme.font,
                font_size=self.theme.label_size,
                color=self.theme.text_color,
            ).next_to(arrow, side, buff=0.1)
            arrows.add(VGroup(arrow, label))
        return arrows

    def highlight(self, *index: int, color: str | None = None) -> Animation:
        """Return an animation that draws attention to one cell."""
        return Indicate(self.cell(*index), color=color or self.theme.highlight_color)

    def update_values(self, tensor: torch.Tensor) -> Animation:
        """Return an animation that changes the shown values to those of ``tensor``.

        If the grid shows no numbers and is not a heat map, nothing on screen
        depends on the values, so the animation is a short pause.

        Raises:
            TypeError: If ``tensor`` is not a ``torch.Tensor``.
            ValueError: If its shape differs from the drawn one.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"update_values needs a torch.Tensor, got {type(tensor).__name__}")
        if tuple(tensor.shape) != self.shape:
            raise ValueError(
                f"the grid shows shape {self.shape}; the new tensor has shape {tuple(tensor.shape)}"
            )
        self.tensor = tensor
        self.values = tensor.detach().cpu().clone()
        changes: list[Animation] = []
        if self.is_heat_map:
            for cell in self._cells:
                target = cell.square.copy().set_fill(self._heat_color(cell.index), opacity=1)
                changes.append(Transform(cell.square, target))
        elif self.show_values:
            new_labels = self._make_labels(
                [c.index for c in self._cells], [c.square for c in self._cells]
            )
            for cell, new_label in zip(self._cells, new_labels, strict=True):
                if cell.label is not None:
                    changes.append(Transform(cell.label, new_label))
        return AnimationGroup(*changes) if changes else Wait(0.5)

    def _make_square(self, index: Sequence[int]) -> Rectangle:
        t = self.theme
        square = Rectangle(
            width=t.cell_size, height=t.cell_size, color=t.stroke_color, stroke_width=2
        )
        if self.is_heat_map:
            fill = self._heat_color(index)
        else:
            # A solid blend of the tint and the background, so a front layer
            # hides the numbers of the layers behind it.
            fill = interpolate_color(
                ManimColor(t.background_color),
                ManimColor(t.dtype_color(self.values.dtype)),
                t.fill_opacity,
            )
        square.set_fill(fill, opacity=1)
        return square.move_to(self._position(index))

    def _make_labels(
        self, indices: Sequence[Sequence[int]], squares: Sequence[Rectangle]
    ) -> list[Text]:
        labels = cell_labels([self.text(*index) for index in indices], squares, self.theme)
        for index, label in zip(indices, labels, strict=True):
            # Numbers of the layers behind would peek out at the edges.
            if self._depth(index) > 0:
                label.set_opacity(0)
        return labels

    def _position(self, index: Sequence[int]) -> np.ndarray:
        t = self.theme
        size = t.cell_size
        cell = self.layout.cell(*index)
        width = self.layout.n_cols * size
        if self.layers == "side_by_side":
            gap = t.slice_gap / 2
            slice_width = self.layout.n_blocks * (width + gap) - gap + t.slice_gap
            x = cell.slice * slice_width + cell.block * (width + gap) + cell.col * size
            return np.array([x, -cell.row * size, 0.0])
        dx, dy = t.block_offset
        slice_width = width + (self.layout.n_blocks - 1) * dx + t.slice_gap
        x = cell.slice * slice_width + cell.col * size + cell.block * dx
        y = -cell.row * size + cell.block * dy
        return np.array([x, y, 0.0])

    def _depth(self, index: Sequence[int]) -> int:
        # How far behind the front a cell is drawn: its layer when stacked, 0 in a row.
        return _block(index) if self.layers == "stacked" else 0

    def _heat_color(self, index: Sequence[int]) -> Any:
        t = self.theme
        values = self.values.real if self.values.is_complex() else self.values
        scale = float(values.abs().max()) if values.dtype != torch.bool else 1.0
        v = float(values[tuple(index)])
        alpha = 0.0 if scale == 0 else min(abs(v) / scale, 1.0)
        end = t.heat_positive if v >= 0 else t.heat_negative
        return interpolate_color(ManimColor(t.heat_zero), ManimColor(end), alpha)


def _block(index: Sequence[int]) -> int:
    return index[-3] if len(index) >= 3 else 0
