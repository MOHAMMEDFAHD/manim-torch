"""What a 2 x 2 matrix does to the plane, computed by PyTorch.

A matrix ``A`` sends the basis vectors to its columns: ``e1`` lands on
``A[:, 0]`` and ``e2`` on ``A[:, 1]``. Every other vector follows, because
``A @ x = x[0] * A[:, 0] + x[1] * A[:, 1]``. The determinant says how areas
scale, and the rank says whether the plane survives or collapses onto a line.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["ColumnSum", "LinearMap2D", "column_sum", "inverse_2d", "linear_map_2d"]


@dataclass(frozen=True)
class LinearMap2D:
    """A 2 x 2 matrix read as a map of the plane.

    Attributes:
        matrix: The matrix as float64, detached from any graph.
        columns: Where ``e1`` and ``e2`` land: ``A[:, 0]`` and ``A[:, 1]``.
        det: ``torch.linalg.det(A)``: how the map scales areas (negative
            means it flips the plane over).
        rank: ``torch.linalg.matrix_rank(A)``: 2 keeps the plane, 1 squashes
            it onto a line, 0 squashes it to the origin.
    """

    matrix: torch.Tensor
    columns: tuple[torch.Tensor, torch.Tensor]
    det: float
    rank: int


def _as_matrix(matrix: torch.Tensor) -> torch.Tensor:
    if not isinstance(matrix, torch.Tensor):
        raise TypeError(f"expected a torch.Tensor, got {type(matrix).__name__}")
    if tuple(matrix.shape) != (2, 2):
        raise ValueError(
            f"expected a 2 x 2 matrix, got shape {tuple(matrix.shape)}; "
            "the plane only has room for 2 x 2 maps"
        )
    if matrix.is_complex():
        raise ValueError("expected a real matrix; a complex one doesn't map the real plane")
    a = matrix.detach().to(torch.float64)
    if not torch.isfinite(a).all():
        raise ValueError("the matrix has inf or nan entries")
    return a


def linear_map_2d(matrix: torch.Tensor) -> LinearMap2D:
    """Read a 2 x 2 tensor as a map of the plane.

    Raises:
        TypeError: If ``matrix`` is not a tensor.
        ValueError: If it is not a real, finite 2 x 2 matrix.

    Example:
        >>> m = linear_map_2d(torch.tensor([[2.0, 1.0], [0.0, 1.0]]))
        >>> m.columns[0].tolist(), m.columns[1].tolist()
        ([2.0, 0.0], [1.0, 1.0])
        >>> m.det, m.rank
        (2.0, 2)
    """
    a = _as_matrix(matrix)
    return LinearMap2D(
        matrix=a,
        columns=(a[:, 0].clone(), a[:, 1].clone()),
        det=float(torch.linalg.det(a)),
        rank=int(torch.linalg.matrix_rank(a)),
    )


@dataclass(frozen=True)
class ColumnSum:
    """``A @ x`` written as a sum of scaled columns.

    Attributes:
        parts: ``x[0] * A[:, 0]`` and ``x[1] * A[:, 1]``.
        total: ``A @ x``, computed by PyTorch's matrix product.
    """

    parts: tuple[torch.Tensor, torch.Tensor]
    total: torch.Tensor


def column_sum(matrix: torch.Tensor, x: torch.Tensor) -> ColumnSum:
    """Split ``A @ x`` into the scaled columns that add up to it.

    Raises:
        ValueError: If ``x`` is not a real vector of length 2, or if the
            parts don't add up to ``A @ x`` (which would mean a PyTorch bug).

    Example:
        >>> s = column_sum(torch.tensor([[2.0, 1.0], [0.0, 1.0]]), torch.tensor([1.0, 1.0]))
        >>> [p.tolist() for p in s.parts], s.total.tolist()
        ([[2.0, 0.0], [1.0, 1.0]], [3.0, 1.0])
    """
    a = _as_matrix(matrix)
    if not isinstance(x, torch.Tensor) or tuple(x.shape) != (2,) or x.is_complex():
        raise ValueError("expected x to be a real tensor of shape (2,)")
    v = x.detach().to(torch.float64)
    parts = (v[0] * a[:, 0], v[1] * a[:, 1])
    total = a @ v
    if not torch.allclose(parts[0] + parts[1], total):
        raise ValueError("the scaled columns don't add up to A @ x")  # pragma: no cover
    return ColumnSum(parts=parts, total=total)


def inverse_2d(matrix: torch.Tensor) -> torch.Tensor:
    """Return ``torch.linalg.inv(A)``, the map that undoes ``A``.

    Raises:
        ValueError: If ``A`` has rank below 2. A map that squashes the plane
            onto a line loses information, so nothing can undo it.

    Example:
        >>> inverse_2d(torch.tensor([[2.0, 0.0], [0.0, 4.0]])).tolist()
        [[0.5, 0.0], [0.0, 0.25]]
    """
    info = linear_map_2d(matrix)
    if info.rank < 2:
        raise ValueError(
            f"this matrix has rank {info.rank}, so it squashes the plane and can't be undone"
        )
    inverse: torch.Tensor = torch.linalg.inv(info.matrix)
    return inverse
