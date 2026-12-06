"""Pure computation for manim-torch.

This package turns PyTorch tensors and recorded graphs into plain data:
cell layouts, storage address maps, broadcast alignments, reduction plans,
graph layouts, traces and formatted numbers.

Rule: nothing in ``manim_torch.core`` may import ``manim``. The test
``tests/core/test_import_rule.py`` enforces it.
"""
