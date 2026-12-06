"""Wires from each element of a view to the storage cell it reads."""

from __future__ import annotations

from typing import Any

import torch
from manim import DOWN, Animation, Dot, Line, Transform, VGroup

from manim_torch.core.storage import shares_storage, storage_map
from manim_torch.mobjects.memory_ribbon import MemoryRibbon
from manim_torch.mobjects.tensor_grid import TensorGrid
from manim_torch.theme import Theme, get_theme

__all__ = ["ViewLink"]


class ViewLink(VGroup):
    """Draw one wire from every cell of a grid to the storage cell it reads.

    Each wire starts with a dot just under the number in an element's cell and ends on
    top of the storage cell that element reads. The grid's strides and offset
    decide where every wire goes. When several elements read the same cell
    (after ``expand``), several wires meet there.

    Place the grid and the ribbon first: the wires are drawn between where
    they are when the link is made. :meth:`rewire` moves the wires to a new view.

    Args:
        grid: A grid drawn from a view of the ribbon's storage.
        ribbon: The storage behind it.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        ValueError: If the grid's tensor does not share the ribbon's storage.

    Example:
        >>> t = torch.arange(6).reshape(2, 3)
        >>> link = ViewLink(TensorGrid(t.T), MemoryRibbon(t))
        >>> len(link.wires)
        6
    """

    def __init__(
        self, grid: TensorGrid, ribbon: MemoryRibbon, theme: Theme | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.theme = theme or get_theme()
        self.ribbon = ribbon
        self.grid = grid
        self.wires = self._wires_for(grid)
        """One line per element of the grid's tensor, in row-major order."""
        self.add(self.wires)

    @property
    def tensor(self) -> torch.Tensor:
        """The view the wires currently follow."""
        return self.grid.tensor

    def rewire(self, grid: TensorGrid) -> Animation:
        """Return an animation that moves the wires to follow another view's grid.

        Raises:
            ValueError: If the new grid's tensor does not share the ribbon's storage.
        """
        new_wires = self._wires_for(grid)
        self.grid = grid
        return Transform(self.wires, new_wires)

    def _wires_for(self, grid: TensorGrid) -> VGroup:
        if not shares_storage(grid.tensor, self.ribbon.tensor):
            raise ValueError(
                "the grid's tensor does not share the ribbon's storage; "
                "draw the ribbon from the same tensor or one of its views"
            )
        color = self.theme.forward_color
        wires = VGroup()
        for index, address in storage_map(grid.tensor).addresses:
            square = grid.cell(*index).square
            # Just under the number, so the dot never covers it.
            start = square.get_center() + DOWN * square.height * 0.32
            line = Line(start, self.ribbon.cell(address).square.get_top(), stroke_width=2.5)
            line.set_stroke(color, opacity=0.85)
            wires.add(VGroup(line, Dot(start, radius=0.05, color=color)))
        # Above the cells and below their numbers (TensorGrid puts numbers at
        # level 2), so a wire is seen leaving its own cell without hiding a number.
        wires.set_z_index(1)
        return wires
