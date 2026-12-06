"""The flat storage behind a tensor, drawn as a row of numbered cells."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from manim import (
    DOWN,
    Animation,
    Arrow,
    ManimColor,
    Rectangle,
    Text,
    Transform,
    VGroup,
    interpolate_color,
)

from manim_torch.core.format import fmt
from manim_torch.core.storage import StorageMap, storage_map, storage_values
from manim_torch.mobjects._cells import cell_labels
from manim_torch.theme import Theme, get_theme

__all__ = ["MemoryRibbon", "RibbonCell"]


class RibbonCell(VGroup):
    """One storage cell: its square, its value and its address underneath."""

    def __init__(self, address: int, square: Rectangle, label: Text, address_label: Text) -> None:
        super().__init__(square, label, address_label)
        self.address = address
        self.square = square
        self.label = label
        self.address_label = address_label


class MemoryRibbon(VGroup):
    """Draw the storage behind a tensor: every element it holds, in address order.

    Cells the tensor reads are drawn bright; cells it skips (for example
    after ``t[:, ::2]``) are drawn dim. An arrow under the addresses starts at
    the tensor's storage offset and can be moved with :meth:`pointer_to`.

    Args:
        tensor: Any view of the storage to draw; its own cells are the bright ones.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        TypeError: If ``tensor`` is not a ``torch.Tensor``.
        ValueError: If the storage is empty or holds more than
            ``theme.max_cells`` elements, or the tensor isn't a plain strided
            CPU tensor.

    Example:
        >>> ribbon = MemoryRibbon(torch.arange(6)[1::2])
        >>> ribbon.used_addresses
        (1, 3, 5)
    """

    def __init__(self, tensor: torch.Tensor, theme: Theme | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"MemoryRibbon needs a torch.Tensor, got {type(tensor).__name__}")
        self.theme = theme or get_theme()
        self.tensor = tensor
        self.map: StorageMap = storage_map(tensor)
        self.values = storage_values(tensor).detach().clone()
        size = self.values.numel()
        if size == 0:
            raise ValueError("the storage is empty; there is nothing to draw")
        if size > self.theme.max_cells:
            raise ValueError(
                f"the storage holds {size} elements; a ribbon draws at most "
                f"{self.theme.max_cells} (raise Theme.max_cells to draw more)"
            )
        self.used_addresses = self.map.used_addresses

        t = self.theme
        squares = [self._make_square(a) for a in range(size)]
        labels = cell_labels(
            [fmt(self.values[a], digits=t.digits) for a in range(size)], squares, t
        )
        self._cells: list[RibbonCell] = []
        for address, (square, label) in enumerate(zip(squares, labels, strict=True)):
            address_label = Text(
                str(address), font=t.font, font_size=t.label_size * 0.8, color=t.muted_text_color
            ).next_to(square, DOWN, buff=0.12)
            if address not in self.used_addresses:
                label.set_opacity(0.45)
            self._cells.append(RibbonCell(address, square, label, address_label))
        self.cells = VGroup(*self._cells)
        """All storage cells, in address order."""
        self.add(self.cells)

        self.pointer = self._make_pointer(self.map.offset)
        """The arrow under the ribbon; it starts at the storage offset."""
        self.add(self.pointer)
        self.move_to(np.zeros(3))

    def cell(self, address: int) -> RibbonCell:
        """Return the cell at storage ``address``.

        Raises:
            ValueError: If the address is outside the storage.
        """
        if not 0 <= address < len(self._cells):
            raise ValueError(
                f"address {address} is outside the storage, which has addresses "
                f"0 to {len(self._cells) - 1}"
            )
        return self._cells[address]

    def pointer_to(self, address: int) -> Animation:
        """Return an animation that moves the arrow to storage ``address``."""
        return Transform(self.pointer, self._make_pointer(address))

    def _make_pointer(self, address: int) -> Arrow:
        # Below the address numbers, pointing up, so it never meets the wires
        # that arrive from above.
        tip = self.cell(address).address_label.get_bottom() + DOWN * 0.08
        return Arrow(
            tip + DOWN * self.theme.cell_size * 1.1,
            tip,
            buff=0,
            stroke_width=4,
            max_tip_length_to_length_ratio=0.35,
            color=self.theme.highlight_color,
        )

    def _make_square(self, address: int) -> Rectangle:
        t = self.theme
        used = address in self.map.used_addresses
        tint = interpolate_color(
            ManimColor(t.background_color),
            ManimColor(t.dtype_color(self.values.dtype)),
            t.fill_opacity if used else t.fill_opacity * 0.3,
        )
        square = Rectangle(
            width=t.cell_size, height=t.cell_size, color=t.stroke_color, stroke_width=2
        )
        square.set_fill(tint, opacity=1)
        return square.move_to(np.array([address * t.cell_size, 0.0, 0.0]))
