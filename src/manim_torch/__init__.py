"""manim-torch: animations of what PyTorch does inside, made with Manim Community.

Every number a manim-torch scene shows comes from PyTorch when the scene
renders. The maths lives in :mod:`manim_torch.core`, which never imports
Manim; the drawings only turn its results into shapes.
"""

from __future__ import annotations

from manim_torch.theme import Theme, get_theme, set_theme

__version__ = "0.0.1.dev0"

__all__ = ["Theme", "__version__", "get_theme", "set_theme"]
