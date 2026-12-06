"""Pure computation for manim-torch.

This package turns PyTorch tensors and recorded graphs into plain data that
the drawing layers turn into shapes:

- :mod:`~manim_torch.core.format`: ``fmt``, the single number formatter.
- :mod:`~manim_torch.core.layout`: where each element sits in a grid of cells.
- :mod:`~manim_torch.core.storage`: the storage address of every element.
- :mod:`~manim_torch.core.broadcast`: how shapes line up when they broadcast.
- :mod:`~manim_torch.core.reduce`: which elements a reduction combines.
- :mod:`~manim_torch.core.recorder`: ``OpRecorder``, which writes down the
  operations a block of PyTorch code runs, as a graph.
- :mod:`~manim_torch.core.graph_layout`: where each node of that graph sits.
- :mod:`~manim_torch.core.linear_map`: what a 2 x 2 matrix does to the plane.
- :mod:`~manim_torch.core.mlp`: one example forward and backward through a
  small network, with every activation, error signal and gradient.
- :mod:`~manim_torch.core.snippet`: runs a short code snippet and keeps what
  it printed, for code panels.
- :mod:`~manim_torch.core.trace`: every value a film shows, as JSON for the
  project website.
- :mod:`~manim_torch.core.eigen`: the vectors a 2 x 2 matrix keeps on their
  own line, and how much it stretches them.

Rule: nothing in ``manim_torch.core`` may import ``manim``. The test
``tests/core/test_import_rule.py`` enforces it.
"""
