"""Eigenvalues and eigenvectors of a 2 x 2 matrix, computed by PyTorch.

An eigenvector ``v`` of ``A`` is a vector that ``A`` keeps on its own line:
``A @ v = λ v``. The number ``λ`` is its eigenvalue, the factor it is
stretched by. A symmetric matrix always has two real eigenvalues with
perpendicular eigenvectors (``torch.linalg.eigh``). Other matrices can have
complex eigenvalues instead (``torch.linalg.eig``), and then no real vector
stays on its line: a rotation is the usual example.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from manim_torch.core.linear_map import linear_map_2d

__all__ = ["Eigen2D", "eigen_2d", "stays_on_line", "unit_fan"]


@dataclass(frozen=True)
class Eigen2D:
    """The eigenvalues and eigenvectors of a 2 x 2 matrix.

    Attributes:
        values: Real float64 eigenvalues when they are real (ascending for a
            symmetric matrix, as ``eigh`` returns them), otherwise the
            complex128 values from ``torch.linalg.eig``.
        vectors: Unit eigenvectors as the columns of a float64 matrix, or
            ``None`` when the eigenvalues are complex. Each one is only fixed
            up to its sign.
        symmetric: Whether ``A`` equals its transpose, so ``eigh`` was used.
    """

    values: torch.Tensor
    vectors: torch.Tensor | None
    symmetric: bool

    @property
    def real(self) -> bool:
        """Whether the eigenvalues are real, so real vectors stay on their lines."""
        return not self.values.is_complex()


def eigen_2d(matrix: torch.Tensor) -> Eigen2D:
    """Find the eigenvalues and eigenvectors of a real 2 x 2 matrix.

    A symmetric matrix goes to ``torch.linalg.eigh``. Any other matrix goes to
    ``torch.linalg.eig``. If all of its eigenvalues have zero imaginary part,
    they are returned as real numbers with real unit eigenvectors.

    Raises:
        ValueError: If ``matrix`` is not a real, finite 2 x 2 matrix.

    Example:
        >>> e = eigen_2d(torch.tensor([[2.0, 1.0], [1.0, 2.0]]))
        >>> e.values.tolist(), e.symmetric
        ([1.0, 3.0], True)
        >>> eigen_2d(torch.tensor([[0.0, -1.0], [1.0, 0.0]])).values.tolist()
        [1j, -1j]
    """
    a = linear_map_2d(matrix).matrix
    if torch.equal(a, a.T):
        values, vectors = torch.linalg.eigh(a)
        return Eigen2D(values=values, vectors=vectors, symmetric=True)
    values, vectors = torch.linalg.eig(a)
    if bool((values.imag == 0).all()):
        real = vectors.real
        real = real / torch.linalg.vector_norm(real, dim=0)
        return Eigen2D(values=values.real, vectors=real, symmetric=False)
    return Eigen2D(values=values, vectors=None, symmetric=False)


def stays_on_line(matrix: torch.Tensor, vector: torch.Tensor, tol: float = 1e-9) -> bool:
    """Whether ``A @ v`` lies on the same line through the origin as ``v``.

    Two plane vectors are on one line when their cross product
    ``(A v)[0] * v[1] - (A v)[1] * v[0]`` is zero. ``tol`` is relative to
    the lengths, so the answer doesn't depend on how long ``v`` is. A vector
    that ``A`` sends to zero (up to rounding) counts as staying: its
    eigenvalue is 0.

    Example:
        >>> A = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
        >>> stays_on_line(A, torch.tensor([1.0, 1.0])), stays_on_line(A, torch.tensor([1.0, 0.0]))
        (True, False)
    """
    a = linear_map_2d(matrix).matrix
    v = vector.detach().to(torch.float64)
    av = a @ v
    v_len = float(torch.linalg.vector_norm(v))
    av_len = float(torch.linalg.vector_norm(av))
    # Sent (almost) to zero, measured against how big A is: that is λ = 0.
    if av_len <= tol * float(torch.linalg.matrix_norm(a)) * v_len:
        return True
    cross = float(av[0] * v[1] - av[1] * v[0])
    return abs(cross) <= tol * av_len * v_len


def unit_fan(count: int) -> torch.Tensor:
    """Return ``count`` unit vectors spread evenly around the circle, as rows.

    Row ``k`` is ``(cos θ, sin θ)`` with ``θ = 2πk / count``, in float64.

    Raises:
        ValueError: If ``count`` is less than 1.

    Example:
        >>> unit_fan(4).round().tolist()
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [-0.0, -1.0]]
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    angles = torch.arange(count, dtype=torch.float64) * (2 * math.pi / count)
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
