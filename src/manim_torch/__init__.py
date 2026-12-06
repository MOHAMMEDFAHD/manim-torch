"""manim-torch: animate what happens inside PyTorch with Manim Community.

Every number a manim-torch scene shows is computed by PyTorch at render time.
All computation lives in :mod:`manim_torch.core`, which never imports Manim;
the drawing layers (mobjects, scenes, animations) only turn those results into
shapes.
"""

__version__ = "0.0.1.dev0"

__all__ = ["__version__"]
