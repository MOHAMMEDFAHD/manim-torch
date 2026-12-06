"""Where each element of a tensor sits when it is drawn as a grid of cells.

A tensor of any rank is laid out with the same four coordinates:

- ``col``: position along the last dimension,
- ``row``: position along the second-to-last dimension,
- ``block``: position along the third-to-last dimension (stacked layers),
- ``slice``: the remaining leading dimensions, counted in row-major order
  (a row of rank-3 slices for tensors of rank 4 and above).

A rank-1 tensor is a single row, so its elements have ``row == 0``. A rank-0
tensor has one cell at the origin.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

__all__ = ["Cell", "GridLayout", "grid_layout", "normalize_index"]


@dataclass(frozen=True)
class Cell:
    """One element of a tensor and where it is drawn."""

    index: tuple[int, ...]
    """The element's index in the tensor, one entry per dimension."""
    slice: int
    """Which rank-3 slice holds the cell (0 for tensors of rank 3 or less)."""
    block: int
    """Which layer of the slice holds the cell (the third-to-last dimension)."""
    row: int
    """Row inside the layer (the second-to-last dimension)."""
    col: int
    """Column inside the row (the last dimension)."""


@dataclass(frozen=True)
class GridLayout:
    """The grid layout of a tensor shape, with one :class:`Cell` per element."""

    shape: tuple[int, ...]
    n_slices: int
    n_blocks: int
    n_rows: int
    n_cols: int
    cells: tuple[Cell, ...]
    """All cells in row-major order, so ``cells[k]`` holds element ``k`` of ``t.flatten()``."""

    @property
    def rank(self) -> int:
        """Number of dimensions of the shape."""
        return len(self.shape)

    def cell(self, *index: int) -> Cell:
        """Return the cell of the element at ``index``; negative indices count from the end.

        Raises:
            ValueError: If the index has the wrong length or is out of range.
        """
        idx = normalize_index(index, self.shape)
        return self.cells[_flat_position(idx, self.shape)]


def grid_layout(shape: torch.Size | Sequence[int] | torch.Tensor) -> GridLayout:
    """Lay out every element of a tensor shape as a cell.

    Args:
        shape: A shape, or a tensor whose shape is used.

    Returns:
        The layout, with cells in row-major order.

    Raises:
        ValueError: If a size is negative.

    Example:
        >>> layout = grid_layout(torch.zeros(2, 3))
        >>> layout.cell(1, 2)
        Cell(index=(1, 2), slice=0, block=0, row=1, col=2)
    """
    dims = tuple(int(n) for n in (shape.shape if isinstance(shape, torch.Tensor) else shape))
    if any(n < 0 for n in dims):
        raise ValueError(f"sizes must be zero or positive, got shape {dims}")
    rank = len(dims)
    n_cols = dims[-1] if rank >= 1 else 1
    n_rows = dims[-2] if rank >= 2 else 1
    n_blocks = dims[-3] if rank >= 3 else 1
    lead = dims[:-3] if rank >= 4 else ()
    n_slices = math.prod(lead)
    cells = []
    for index in itertools.product(*(range(n) for n in dims)):
        col = index[-1] if rank >= 1 else 0
        row = index[-2] if rank >= 2 else 0
        block = index[-3] if rank >= 3 else 0
        slice_ = _flat_position(index[:-3], lead) if rank >= 4 else 0
        cells.append(Cell(index=index, slice=slice_, block=block, row=row, col=col))
    return GridLayout(
        shape=dims,
        n_slices=n_slices,
        n_blocks=n_blocks,
        n_rows=n_rows,
        n_cols=n_cols,
        cells=tuple(cells),
    )


def normalize_index(index: Sequence[int], shape: Sequence[int]) -> tuple[int, ...]:
    """Check an index against a shape and turn negative entries into positive ones.

    Raises:
        ValueError: If the index has the wrong length or an entry is out of range.

    Example:
        >>> normalize_index((-1, 0), (3, 4))
        (2, 0)
    """
    if len(index) != len(shape):
        raise ValueError(
            f"index {tuple(index)} has {len(index)} entries; the shape {tuple(shape)} "
            f"needs {len(shape)}"
        )
    out = []
    for dim, (i, n) in enumerate(zip(index, shape, strict=True)):
        j = int(i) + n if int(i) < 0 else int(i)
        if not 0 <= j < n:
            raise ValueError(f"index {i} is out of range for dimension {dim} of size {n}")
        out.append(j)
    return tuple(out)


def _flat_position(index: Sequence[int], shape: Sequence[int]) -> int:
    position = 0
    for i, n in zip(index, shape, strict=True):
        position = position * n + i
    return position
