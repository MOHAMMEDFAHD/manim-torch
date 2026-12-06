"""How PyTorch lines up shapes when it broadcasts them.

Broadcasting compares shapes from the right. A shorter shape is padded with
size-1 dimensions on the left; then, at every position, the sizes must be
equal or one of them must be 1. A size-1 dimension is stretched to the other
size without copying: the stretched tensor gets stride 0 along it, so every
position reads the same storage cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import torch

__all__ = [
    "AxisRole",
    "BroadcastPlan",
    "OperandAlignment",
    "broadcast_plan",
    "expanded_strides",
    "stride_zero_axes",
]

ShapeLike = torch.Size | Sequence[int] | torch.Tensor


class AxisRole(StrEnum):
    """What happens to one dimension of an operand when it is broadcast."""

    MATCH = "match"
    """The operand already has the result's size."""
    STRETCHED = "stretched"
    """The operand has size 1 there and is stretched to the result's size."""
    ADDED = "added"
    """The operand has no dimension there; a size-1 one is added on the left."""


@dataclass(frozen=True)
class OperandAlignment:
    """One operand of a broadcast, lined up against the result."""

    shape: tuple[int, ...]
    """The operand's own shape."""
    padded: tuple[int, ...]
    """The shape padded on the left with 1s to the result's rank."""
    roles: tuple[AxisRole, ...]
    """What happens at each dimension of the result."""


@dataclass(frozen=True)
class BroadcastPlan:
    """How several shapes broadcast to one result shape."""

    result: tuple[int, ...]
    operands: tuple[OperandAlignment, ...]


def broadcast_plan(*shapes: ShapeLike) -> BroadcastPlan:
    """Line up shapes the way PyTorch broadcasting does.

    Args:
        *shapes: One or more shapes, or tensors whose shapes are used.

    Returns:
        The result shape and, for each operand, its padded shape and the role
        of every dimension.

    Raises:
        ValueError: If no shape is given, or the shapes cannot be
            broadcast; the message names the dimension and the sizes that clash.

    Example:
        >>> plan = broadcast_plan((3, 1), (4,))
        >>> plan.result
        (3, 4)
        >>> [r.value for r in plan.operands[1].roles]
        ['added', 'match']
    """
    if not shapes:
        raise ValueError("broadcast_plan needs at least one shape")
    dims = [_as_shape(s) for s in shapes]
    rank = max(len(d) for d in dims)
    padded = [(1,) * (rank - len(d)) + d for d in dims]
    result: list[int] = []
    for axis in range(rank):
        size = 1
        for k, p in enumerate(padded):
            n = p[axis]
            if n == 1:
                continue
            if size not in (1, n):
                raise ValueError(
                    f"cannot broadcast shapes {', '.join(str(d) for d in dims)}: at dimension "
                    f"{axis - rank} the sizes are {size} and {n} (operand {k}); sizes must be "
                    "equal or one of them must be 1"
                )
            size = n
        result.append(size)
    operands = tuple(
        OperandAlignment(
            shape=d,
            padded=p,
            roles=tuple(_role(axis, rank - len(d), p[axis], result[axis]) for axis in range(rank)),
        )
        for d, p in zip(dims, padded, strict=True)
    )
    return BroadcastPlan(result=tuple(result), operands=operands)


def expanded_strides(tensor: torch.Tensor, shape: ShapeLike) -> tuple[int, ...]:
    """Return the strides ``tensor.expand(shape)`` would have, without expanding.

    Added and stretched dimensions get stride 0; every other dimension keeps
    the tensor's own stride.

    Raises:
        ValueError: If the tensor cannot be expanded to ``shape``.

    Example:
        >>> expanded_strides(torch.zeros(3, 1), (2, 3, 4))
        (0, 1, 0)
    """
    target = _as_shape(shape)
    own = tuple(int(n) for n in tensor.shape)
    if len(own) > len(target):
        raise ValueError(f"cannot expand shape {own} to {target}: the target has fewer dimensions")
    lead = len(target) - len(own)
    own_strides = tuple(int(s) for s in tensor.stride())
    strides = [0] * len(target)
    # Walk from the right, as PyTorch does: a new dimension of size 1 takes the
    # size times the stride of the dimension after it (0 if there is none), and
    # any dimension that changes size gets stride 0.
    for axis in reversed(range(len(target))):
        m = target[axis]
        if axis >= lead:
            n, s = own[axis - lead], own_strides[axis - lead]
            if n not in (m, 1):
                raise ValueError(
                    f"cannot expand shape {own} to {target}: size {n} can only be expanded "
                    "if it is 1"
                )
        else:
            n = 1
            nxt = axis + 1
            s = target[nxt] * strides[nxt] if nxt < len(target) else 0
        strides[axis] = s if n == m else 0
    return tuple(strides)


def stride_zero_axes(tensor: torch.Tensor) -> tuple[int, ...]:
    """Return the dimensions along which ``tensor`` repeats one storage cell.

    These are the dimensions of size above 1 with stride 0, as made by
    ``expand`` or broadcasting.

    Example:
        >>> stride_zero_axes(torch.zeros(3, 1).expand(3, 4))
        (1,)
    """
    return tuple(
        d
        for d, (n, s) in enumerate(zip(tensor.shape, tensor.stride(), strict=True))
        if n > 1 and s == 0
    )


def _as_shape(shape: ShapeLike) -> tuple[int, ...]:
    dims = tuple(int(n) for n in (shape.shape if isinstance(shape, torch.Tensor) else shape))
    if any(n < 0 for n in dims):
        raise ValueError(f"sizes must be zero or positive, got shape {dims}")
    return dims


def _role(axis: int, pad: int, size: int, result: int) -> AxisRole:
    if axis < pad:
        return AxisRole.ADDED
    if size == 1 and result != 1:
        return AxisRole.STRETCHED
    return AxisRole.MATCH
