# API reference

The public API is what each module lists in `__all__`.

## Drawing tensors

```{eval-rst}
.. autoclass:: manim_torch.TensorGrid
   :members: shape, cell, text, axis_arrows, highlight, update_values

.. autoclass:: manim_torch.TensorCell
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
