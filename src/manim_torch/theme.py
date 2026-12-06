"""Sizes, fonts and colours shared by every manim-torch drawing.

The colours come from the Okabe-Ito palette, which stays readable for the
common kinds of colour blindness. Colour never carries meaning on its own:
every cell also shows its value or a caption says what the colour means.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["Theme", "get_theme", "set_theme"]


@dataclass(frozen=True)
class Theme:
    """How manim-torch draws things. Make a changed copy with ``dataclasses.replace``."""

    cell_size: float = 0.6
    """Width and height of one tensor cell, in Manim units."""
    font: str = ""
    """Font for numbers and labels; empty means Manim's default font."""
    font_size: float = 22
    """Font size for the numbers inside cells."""
    label_size: float = 20
    """Font size for captions and axis labels."""
    digits: int = 3
    """Significant digits shown for floating-point values."""
    max_cells: int = 64
    """Above this many elements a tensor is drawn as a heat map, without numbers."""
    block_offset: tuple[float, float] = (0.2, 0.2)
    """How far each deeper layer of a rank-3 tensor sits up and to the right."""
    slice_gap: float = 0.8
    """Space between the rank-3 slices of a tensor of rank 4 or more."""

    background_color: str = "#000000"
    """The scene background; cell tints are blended with it so cells are opaque."""
    text_color: str = "#F2F2F2"
    muted_text_color: str = "#9AA0A6"
    """Grey, for secondary text such as storage addresses."""
    stroke_color: str = "#9AA0A6"
    float_color: str = "#56B4E9"
    """Sky blue, for floating-point tensors."""
    int_color: str = "#009E73"
    """Bluish green, for integer tensors."""
    bool_color: str = "#CC79A7"
    """Reddish purple, for boolean tensors."""
    complex_color: str = "#E69F00"
    """Orange, for complex tensors."""
    ghost_opacity: float = 0.35
    """Opacity of cells that only repeat memory shown elsewhere (stride 0)."""
    fill_opacity: float = 0.25
    """How strongly a cell is tinted with its dtype colour (cells stay opaque)."""

    forward_color: str = "#56B4E9"
    """Values flowing forward through a computation."""
    gradient_color: str = "#E69F00"
    """Gradients flowing backward."""
    highlight_color: str = "#F0E442"
    """Yellow, for drawing attention to a cell."""
    error_color: str = "#D55E00"
    """Vermillion, for things PyTorch refuses (always shown with words too)."""

    i_hat_color: str = "#56B4E9"
    """The first basis vector and the first column of a matrix (sky blue)."""
    j_hat_color: str = "#E69F00"
    """The second basis vector and the second column of a matrix (orange)."""

    heat_negative: str = "#D55E00"
    """Heat-map colour for the most negative value."""
    heat_zero: str = "#2B2B2B"
    """Heat-map colour for zero."""
    heat_positive: str = "#56B4E9"
    """Heat-map colour for the most positive value."""

    def __post_init__(self) -> None:
        if self.cell_size <= 0:
            raise ValueError(f"cell_size must be positive, got {self.cell_size}")
        if self.digits < 1:
            raise ValueError(f"digits must be at least 1, got {self.digits}")
        if self.max_cells < 1:
            raise ValueError(f"max_cells must be at least 1, got {self.max_cells}")
        if not 0 <= self.ghost_opacity <= 1:
            raise ValueError(f"ghost_opacity must be between 0 and 1, got {self.ghost_opacity}")
        if not 0 <= self.fill_opacity <= 1:
            raise ValueError(f"fill_opacity must be between 0 and 1, got {self.fill_opacity}")

    def dtype_color(self, dtype: torch.dtype) -> str:
        """Return the tint used for cells of this dtype.

        Example:
            >>> Theme().dtype_color(torch.int64)
            '#009E73'
        """
        if dtype == torch.bool:
            return self.bool_color
        if dtype.is_complex:
            return self.complex_color
        if dtype.is_floating_point:
            return self.float_color
        return self.int_color


_current = Theme()


def get_theme() -> Theme:
    """Return the theme new drawings use."""
    return _current


def set_theme(theme: Theme) -> None:
    """Make ``theme`` the one new drawings use. Existing drawings keep theirs.

    Example:
        >>> from dataclasses import replace
        >>> set_theme(replace(get_theme(), digits=2))
        >>> get_theme().digits
        2
        >>> set_theme(Theme())
    """
    global _current
    if not isinstance(theme, Theme):
        raise TypeError(f"set_theme needs a Theme, got {type(theme).__name__}")
    _current = theme
