# API reference

The public API is what each module lists in `__all__`. Everything in
`manim_torch.core` is plain Python and PyTorch: it never imports Manim, and
every result it returns is checked against PyTorch in the test suite.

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
