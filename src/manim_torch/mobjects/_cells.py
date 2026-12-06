"""Small helpers shared by the drawings that put numbers in cells."""

from __future__ import annotations

from collections.abc import Sequence

from manim import Mobject, Text

from manim_torch.theme import Theme


def cell_labels(
    texts: Sequence[str],
    squares: Sequence[Mobject],
    theme: Theme,
    font_size: float | None = None,
) -> list[Text]:
    """Make one label per square, all at the same size, each centred in its square.

    If the widest label doesn't fit its cell, every label shrinks by the same
    amount, so the numbers in one drawing never change size from cell to cell.
    """
    labels = [
        Text(text, font=theme.font, font_size=font_size or theme.font_size, color=theme.text_color)
        for text in texts
    ]
    if labels:
        widest = max(label.width for label in labels)
        if widest > theme.cell_size * 0.85:
            factor = theme.cell_size * 0.85 / widest
            for label in labels:
                label.scale(factor)
    for label, square in zip(labels, squares, strict=True):
        label.move_to(square.get_center())
    return labels
