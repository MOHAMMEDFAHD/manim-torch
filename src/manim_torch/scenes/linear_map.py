"""A Manim linear-transformation scene whose matrices are torch tensors."""

from __future__ import annotations

from typing import Any

import torch
from manim import Arrow, LinearTransformationScene, Mobject, Transform
from manim.typing import MappingFunction

from manim_torch.core.linear_map import LinearMap2D, inverse_2d, linear_map_2d
from manim_torch.mobjects.tensor_grid import TensorGrid
from manim_torch.theme import Theme, get_theme

__all__ = ["TorchLinearMapScene"]


class TorchLinearMapScene(LinearTransformationScene):
    """Move the plane with a 2 x 2 torch matrix.

    This is Manim's :class:`~manim.LinearTransformationScene`, with the
    basis vectors in the theme's colours and methods that take tensors. The
    matrix is checked first (real, finite, 2 x 2), so a wrong one raises a
    clear error instead of drawing something misleading.

    Args:
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        **kwargs: Passed on to :class:`~manim.LinearTransformationScene`.

    Example:
        .. code-block:: python

            class Shear(TorchLinearMapScene):
                def construct(self):
                    A = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
                    self.add_torch_vector(torch.tensor([1.0, 1.0]))
                    self.apply_torch_matrix(A)
    """

    def __init__(self, theme: Theme | None = None, **kwargs: Any) -> None:
        self.theme = theme or get_theme()
        kwargs.setdefault("i_hat_color", self.theme.i_hat_color)
        kwargs.setdefault("j_hat_color", self.theme.j_hat_color)
        super().__init__(**kwargs)
        self.applied: list[torch.Tensor] = []
        """Every matrix applied so far, as float64, oldest first."""
        # Mobjects carried along by the plane. Manim keeps these in
        # ``moving_mobjects``, but its renderer uses that same name for
        # something else, so a second matrix crashed. See docs/decisions.md.
        self.carried: list[Mobject] = []

    def add_moving_mobject(self, mobject: Mobject, target_mobject: Mobject | None = None) -> None:
        """Carry ``mobject`` along with the plane: its centre follows each matrix.

        ``target_mobject`` is accepted to match Manim's signature, but a fresh
        target is made for every matrix.
        """
        self.carried.append(mobject)

    def get_moving_mobject_movement(self, func: MappingFunction) -> Transform:
        """Move each carried mobject so its centre lands where the map sends it."""
        for mob in self.carried:
            mob.target = mob.copy().move_to(func(mob.get_center()))
        return self.get_piece_movement(self.carried)

    @property
    def total_matrix(self) -> torch.Tensor:
        """The one matrix that does everything applied so far: the last one times the rest."""
        total = torch.eye(2, dtype=torch.float64)
        for matrix in self.applied:
            total = matrix @ total
        return total

    def apply_torch_matrix(self, matrix: torch.Tensor, **kwargs: Any) -> LinearMap2D:
        """Play the plane moving under ``matrix`` and return what the map does.

        Args:
            matrix: A real, finite 2 x 2 tensor.
            **kwargs: Passed on to the animation, such as ``run_time``.

        Raises:
            ValueError: If the matrix is not a real, finite 2 x 2 matrix.
        """
        info = linear_map_2d(matrix)
        self.apply_matrix(info.matrix.numpy(), **kwargs)
        self.applied.append(info.matrix)
        return info

    def undo_last(self, **kwargs: Any) -> LinearMap2D:
        """Play the inverse of the last matrix, putting the plane back.

        Raises:
            ValueError: If nothing was applied, or the last matrix squashed
                the plane (rank below 2), so it can't be undone.
        """
        if not self.applied:
            raise ValueError("no matrix has been applied, so there is nothing to undo")
        inverse = inverse_2d(self.applied[-1])
        self.applied.pop()
        info = linear_map_2d(inverse)
        self.apply_matrix(inverse.numpy(), **kwargs)
        return info

    def add_torch_vector(
        self, vector: torch.Tensor, color: str | None = None, animate: bool = True, **kwargs: Any
    ) -> Arrow:
        """Draw a vector from the origin that moves with the plane.

        Args:
            vector: A real tensor of shape ``(2,)``.
            color: Defaults to the theme's highlight colour.
            animate: Grow the arrow in, or just add it.
            **kwargs: Passed on to :meth:`~manim.LinearTransformationScene.add_vector`.

        Raises:
            ValueError: If ``vector`` is not a real tensor of shape ``(2,)``.
        """
        if not isinstance(vector, torch.Tensor) or tuple(vector.shape) != (2,):
            raise ValueError("expected a tensor of shape (2,)")
        if vector.is_complex():
            raise ValueError("expected a real vector")
        coords = vector.detach().to(torch.float64).tolist()
        arrow: Arrow = self.add_vector(
            coords, color=color or self.theme.highlight_color, animate=animate, **kwargs
        )
        return arrow

    def matrix_mobject(self, matrix: torch.Tensor) -> TensorGrid:
        """Draw a 2 x 2 matrix as a grid, each column in its basis vector's colour.

        The first column is where the first basis vector lands, so it gets
        the same colour; likewise the second. The grid is not moved by
        :meth:`apply_torch_matrix`.

        Raises:
            ValueError: If the matrix is not a real, finite 2 x 2 matrix.
        """
        info = linear_map_2d(matrix)
        grid = TensorGrid(info.matrix, theme=self.theme)
        for column, color in enumerate((self.theme.i_hat_color, self.theme.j_hat_color)):
            for row in range(2):
                grid.cell(row, column).square.set_fill(color, opacity=0.45)
        return grid
