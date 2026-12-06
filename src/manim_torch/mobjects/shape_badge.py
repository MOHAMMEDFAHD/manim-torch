"""A line of text with a tensor's shape, strides, offset, dtype and contiguity."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from manim import Text

from manim_torch.core.storage import LayoutSummary, summarize_layout
from manim_torch.theme import Theme, get_theme

__all__ = ["ShapeBadge"]


class ShapeBadge(Text):
    """Show a tensor's layout, for example ``shape (3, 2)   stride (1, 3) ...``.

    Give it a tensor, or a function that returns the tensor to show. With a
    function, the badge checks it on every frame and rewrites itself when the
    layout changes, so it can follow a variable as a scene changes it.

    Args:
        source: A tensor, or a function returning one.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.Text`.

    Example:
        >>> ShapeBadge(torch.zeros(2, 3)).summary.strides
        (3, 1)
    """

    def __init__(
        self,
        source: torch.Tensor | Callable[[], torch.Tensor],
        theme: Theme | None = None,
        **kwargs: Any,
    ) -> None:
        self.theme = theme or get_theme()
        self._get = _as_getter(source)
        self.summary: LayoutSummary = summarize_layout(self._get())
        self._kwargs = kwargs
        super().__init__(self.summary.text(), **self._style(), **kwargs)
        if callable(source) and not isinstance(source, torch.Tensor):
            self.add_updater(lambda badge: badge.refresh())

    def refresh(self) -> ShapeBadge:
        """Read the tensor again and rewrite the badge if its layout changed."""
        summary = summarize_layout(self._get())
        if summary != self.summary:
            self.summary = summary
            new = Text(summary.text(), **self._style(), **self._kwargs)
            new.move_to(self.get_center())
            self.become(new)
            # become() copies the drawing but not Text's own record of its words.
            self.text = new.text
            self.original_text = new.original_text
        return self

    def _style(self) -> dict[str, Any]:
        t = self.theme
        return {"font": t.font, "font_size": t.label_size, "color": t.text_color}


def _as_getter(
    source: torch.Tensor | Callable[[], torch.Tensor],
) -> Callable[[], torch.Tensor]:
    if isinstance(source, torch.Tensor):
        return lambda: source
    if callable(source):
        return source
    raise TypeError(f"ShapeBadge needs a tensor or a function, got {type(source).__name__}")
