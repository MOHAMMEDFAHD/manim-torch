# API reference

The public API is what each module lists in `__all__`.

## Drawing tensors

```{eval-rst}
.. autoclass:: manim_torch.TensorGrid
   :members: shape, cell, text, axis_arrows, highlight, update_values

.. autoclass:: manim_torch.TensorCell
```

## Drawing a matrix on paper

```{eval-rst}
.. autoclass:: manim_torch.BracketMatrix
   :members: shape, cell, text, row, column, boxes, update_values
```

## Drawing memory

```{eval-rst}
.. autoclass:: manim_torch.MemoryRibbon
   :members: cell, pointer_to

.. autoclass:: manim_torch.RibbonCell

.. autoclass:: manim_torch.ViewLink
   :members: tensor, rewire

.. autoclass:: manim_torch.ShapeBadge
   :members: refresh
```

## Drawing a computation

```{eval-rst}
.. autoclass:: manim_torch.CompGraph
   :members: box, forward_tokens, backward_tokens, grad_label

.. autoclass:: manim_torch.GraphBox
```

## Showing code

```{eval-rst}
.. autoclass:: manim_torch.CodePanel
   :members: focus, output

.. autoclass:: manim_torch.CodeLines
   :members: line, source
```

## Plotting without LaTeX

```{eval-rst}
.. autoclass:: manim_torch.TextAxes
   :members: label_texts
```

## Drawing a network

```{eval-rst}
.. autoclass:: manim_torch.MLPDiagram
   :members: edge, forward_animation, backward_animation, gradient_edges, weight_edges, show_labels, hide_labels
```

## Moving the plane

```{eval-rst}
.. autoclass:: manim_torch.TorchLinearMapScene
   :members: total_matrix, apply_torch_matrix, undo_last, add_torch_vector, matrix_mobject, show_eigenvectors, add_moving_mobject

.. autoclass:: manim_torch.scenes.EigenLines
```

## Theme

```{eval-rst}
.. automodule:: manim_torch.theme
   :members:
```

## The core

Everything below is plain Python and PyTorch. It never imports Manim, and
every result is checked against PyTorch in the tests.

## Number formatting

```{eval-rst}
.. automodule:: manim_torch.core.format
   :members:
```

## Grid layout

```{eval-rst}
.. automodule:: manim_torch.core.layout
   :members:
```

## Storage

```{eval-rst}
.. automodule:: manim_torch.core.storage
   :members:
```

## Broadcasting

```{eval-rst}
.. automodule:: manim_torch.core.broadcast
   :members:
```

## Reductions

```{eval-rst}
.. automodule:: manim_torch.core.reduce
   :members:
```

## Recording a computation

```{eval-rst}
.. automodule:: manim_torch.core.recorder
   :members:
```

## Graph layout

```{eval-rst}
.. automodule:: manim_torch.core.graph_layout
   :members:
```

## Linear maps

```{eval-rst}
.. automodule:: manim_torch.core.linear_map
   :members:
```

## Eigenvalues and eigenvectors

```{eval-rst}
.. automodule:: manim_torch.core.eigen
   :members:
```

## Small networks

```{eval-rst}
.. automodule:: manim_torch.core.mlp
   :members:
```

## Trace files

```{eval-rst}
.. automodule:: manim_torch.core.trace
   :members:
```

## Running snippets

```{eval-rst}
.. automodule:: manim_torch.core.snippet
   :members:
```
