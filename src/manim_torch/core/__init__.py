"""Pure computation for manim-torch.

This package turns PyTorch tensors and recorded graphs into plain data that
the drawing layers turn into shapes:

- :mod:`~manim_torch.core.format`: ``fmt``, the single number formatter.
- :mod:`~manim_torch.core.layout`: where each element sits in a grid of cells.
- :mod:`~manim_torch.core.storage`: the storage address of every element.
- :mod:`~manim_torch.core.broadcast`: how shapes line up when they broadcast.
- :mod:`~manim_torch.core.reduce`: which elements a reduction combines.

Rule: nothing in ``manim_torch.core`` may import ``manim``. The test
``tests/core/test_import_rule.py`` enforces it.
"""
