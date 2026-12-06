"""Which elements a reduction combines into each output element.

A reduction such as ``t.sum(dim=1)`` or ``t.amax(dim=(0, 2))`` merges every
element that differs only along the reduced dimensions into one output
element. A :class:`ReductionPlan` lists, for each output element, the input
elements it combines, so a scene can show them sliding together before
PyTorch's own result is written in their place.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from manim_torch.core.layout import normalize_index

__all__ = ["ReductionGroup", "ReductionPlan", "reduction_plan"]

ShapeLike = torch.Size | Sequence[int] | torch.Tensor


@dataclass(frozen=True)
class ReductionGroup:
    """The input elements one output element combines."""

    output_index: tuple[int, ...]
    """The output element's index in the result (with ``keepdim`` applied)."""
    input_indices: tuple[tuple[int, ...], ...]
    """The input elements it combines, in row-major order."""


@dataclass(frozen=True)
class ReductionPlan:
    """A reduction of one shape along some dimensions."""

    input_shape: tuple[int, ...]
    dims: tuple[int, ...]
    """The reduced dimensions, non-negative and sorted."""
    keepdim: bool
    output_shape: tuple[int, ...]
    """The result's shape, as PyTorch computes it."""
    groups: tuple[ReductionGroup, ...]
    """One group per output element, in row-major order of the result."""

    def group(self, *output_index: int) -> ReductionGroup:
        """Return the group of the output element at ``output_index``.

        Raises:
            ValueError: If the index has the wrong length or is out of range.
        """
        idx = normalize_index(output_index, self.output_shape)
        position = 0
        for i, n in zip(idx, self.output_shape, strict=True):
            position = position * n + i
        return self.groups[position]


def reduction_plan(
    shape: ShapeLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
) -> ReductionPlan:
    """Plan a reduction of ``shape`` along ``dim``, the way ``torch.sum`` reduces.

    Args:
        shape: The input shape, or a tensor whose shape is used.
        dim: A dimension, several dimensions, or ``None`` for all of them.
            Negative dimensions count from the end. An empty sequence also
            means all dimensions, as it does in PyTorch.
        keepdim: Keep reduced dimensions with size 1, as PyTorch's ``keepdim``.

    Returns:
        The plan, with one group of input elements per output element.

    Raises:
        ValueError: If a dimension is out of range or repeated, or ``dim`` is
            given for a 0-d shape.

    Example:
        >>> plan = reduction_plan((2, 3), dim=1)
        >>> plan.output_shape
        (2,)
        >>> plan.group(0).input_indices
        ((0, 0), (0, 1), (0, 2))
    """
    dims_in = tuple(int(n) for n in (shape.shape if isinstance(shape, torch.Tensor) else shape))
    if any(n < 0 for n in dims_in):
        raise ValueError(f"sizes must be zero or positive, got shape {dims_in}")
    rank = len(dims_in)
    reduced = _normalize_dims(dim, rank)
    kept = tuple(d for d in range(rank) if d not in reduced)
    if keepdim:
        output_shape = tuple(1 if d in reduced else dims_in[d] for d in range(rank))
    else:
        output_shape = tuple(dims_in[d] for d in kept)

    groups = []
    for kept_index in itertools.product(*(range(dims_in[d]) for d in kept)):
        members = []
        for reduced_index in itertools.product(*(range(dims_in[d]) for d in reduced)):
            full = [0] * rank
            for d, i in zip(kept, kept_index, strict=True):
                full[d] = i
            for d, i in zip(reduced, reduced_index, strict=True):
                full[d] = i
            members.append(tuple(full))
        if keepdim:
            out = [0] * rank
            for d, i in zip(kept, kept_index, strict=True):
                out[d] = i
            output_index = tuple(out)
        else:
            output_index = tuple(kept_index)
        groups.append(ReductionGroup(output_index=output_index, input_indices=tuple(members)))
    return ReductionPlan(
        input_shape=dims_in,
        dims=reduced,
        keepdim=keepdim,
        output_shape=output_shape,
        groups=tuple(groups),
    )


def _normalize_dims(dim: int | Sequence[int] | None, rank: int) -> tuple[int, ...]:
    if dim is None:
        return tuple(range(rank))
    if rank == 0:
        raise ValueError("a 0-d tensor has no dimension to reduce; use dim=None")
    requested = (dim,) if isinstance(dim, int) else tuple(dim)
    if not requested:
        # PyTorch reduces every dimension when dim is an empty sequence.
        return tuple(range(rank))
    out = []
    for d in requested:
        if not -rank <= d < rank:
            raise ValueError(f"dimension {d} is out of range for a tensor of rank {rank}")
        nd = d % rank
        if nd in out:
            raise ValueError(f"dimension {d} is repeated in dim={requested}")
        out.append(nd)
    return tuple(sorted(out))
