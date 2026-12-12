"""Lines of code shown as text, with results written in their comments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from manim import DOWN, LEFT, Text, VGroup

from manim_torch.theme import Theme, get_theme

__all__ = ["CodeLines"]


class CodeLines(VGroup):
    """A few lines of code, left-aligned in a monospace font.

    :class:`~manim_torch.CodePanel` runs its code and shows the output. This
    only shows text: use it for short calls whose results are already known
    and written in a comment, such as ``torch.trapezoid(y, x)  # 1.99984``.

    If the widest line is wider than ``max_width``, the whole block shrinks by
    one factor, so every line keeps the same size.

    Args:
        *lines: The lines, top to bottom. An empty string is a blank line.
        colors: Colour for some lines, by index, such as
            ``{2: theme.error_color}``. The others use the theme's text colour.
        font_size: Size of the text; defaults to the theme's size.
        max_width: Widest the block may be, in scene units.
        line_gap: Space between two lines.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        ValueError: If there are no lines, or a colour index is out of range.

    Example:
        >>> block = CodeLines("x = torch.ones(3)", "x.sum()  # 3")
        >>> len(block), block.source(1)
        (2, 'x.sum()  # 3')
    """

    def __init__(
        self,
        *lines: str,
        colors: Mapping[int, str] | None = None,
        font_size: float | None = None,
        max_width: float = 12.5,
        line_gap: float = 0.25,
        theme: Theme | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not lines:
            raise ValueError("CodeLines needs at least one line")
        self.theme = theme or get_theme()
        colors = dict(colors or {})
        for k in colors:
            if not -len(lines) <= k < len(lines):
                raise ValueError(f"colour index {k} is outside {len(lines)} lines")
        colors = {k % len(lines): c for k, c in colors.items()}
        self._sources = list(lines)
        size = font_size or self.theme.font_size
        for k, line in enumerate(lines):
            # Text drops a string made only of spaces, so a blank line is a space.
            self.add(
                Text(
                    line or " ",
                    font="Monospace",
                    font_size=size,
                    color=colors.get(k, self.theme.text_color),
                )
            )
        self.arrange(DOWN, aligned_edge=LEFT, buff=line_gap)
        if self.width > max_width:
            self.scale_to_fit_width(max_width)

    def line(self, k: int) -> Text:
        """Line ``k``, counting from 0; negative counts from the end."""
        line = self[k]
        assert isinstance(line, Text)
        return line

    def source(self, k: int) -> str:
        """The text of line ``k`` as it was given, spaces included."""
        return self._sources[k]
