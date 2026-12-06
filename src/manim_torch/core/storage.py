"""How a tensor's elements map onto the one-dimensional storage behind it.

A strided tensor keeps its values in a flat block of memory, its storage.
The element at index ``(i_0, ..., i_{n-1})`` lives at storage address::

    storage_offset + i_0 * stride[0] + ... + i_{n-1} * stride[n-1]

counted in elements, not bytes. Views such as ``t.T``, ``t[1:, ::2]`` or
``t.expand(...)`` share the storage of the tensor they come from and differ
only in shape, strides and offset.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from manim_torch.core.layout import normalize_index

__all__ = [
    "LayoutSummary",
    "StorageMap",
    "contiguous_strides",
    "shares_storage",
    "storage_map",
    "storage_values",
    "summarize_layout",
]


@dataclass(frozen=True)
class StorageMap:
    """The storage address of every element of a tensor."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    """Strides in elements, as returned by ``tensor.stride()``."""
    offset: int
    """Storage offset in elements, as returned by ``tensor.storage_offset()``."""
    element_size: int
    """Bytes per element."""
    storage_size: int
    """Number of elements the storage can hold."""
    addresses: tuple[tuple[tuple[int, ...], int], ...]
    """``(index, address)`` pairs for every element, in row-major index order."""
    is_contiguous: bool
    """Whether PyTorch reports the tensor as contiguous."""

    def address(self, *index: int) -> int:
        """Return the storage address of the element at ``index``.

        Raises:
            ValueError: If the index has the wrong length or is out of range.
        """
        idx = normalize_index(index, self.shape)
        return self.offset + sum(i * s for i, s in zip(idx, self.strides, strict=True))

    @property
    def is_one_to_one(self) -> bool:
        """Whether every element has its own address.

        False for views with stride 0 (such as ``expand``) or other overlapping
        strides, where several elements read the same storage cell.
        """
        used = [address for _, address in self.addresses]
        return len(set(used)) == len(used)

    @property
    def used_addresses(self) -> tuple[int, ...]:
        """The distinct addresses the tensor reads, in increasing order."""
        return tuple(sorted({address for _, address in self.addresses}))

    def elements_at(self, address: int) -> tuple[tuple[int, ...], ...]:
        """Return the indices of all elements stored at ``address`` (none, one, or several)."""
        return tuple(index for index, a in self.addresses if a == address)


@dataclass(frozen=True)
class LayoutSummary:
    """The facts about a tensor's memory layout that a badge shows."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    dtype: str
    """The dtype without the ``torch.`` prefix, such as ``float32``."""
    is_contiguous: bool

    def text(self) -> str:
        """Return the summary as one line of text.

        Example:
            >>> summarize_layout(torch.zeros(2, 3).T).text()
            'shape (3, 2)   stride (1, 3)   offset 0   float32   not contiguous'
        """
        contiguous = "contiguous" if self.is_contiguous else "not contiguous"
        return (
            f"shape {_tuple(self.shape)}   stride {_tuple(self.strides)}   "
            f"offset {self.offset}   {self.dtype}   {contiguous}"
        )


def summarize_layout(tensor: torch.Tensor) -> LayoutSummary:
    """Read a tensor's shape, strides, offset, dtype and contiguity.

    Example:
        >>> summarize_layout(torch.arange(6)[2:]).offset
        2
    """
    _check_plain_strided(tensor)
    return LayoutSummary(
        shape=tuple(int(n) for n in tensor.shape),
        strides=tuple(int(s) for s in tensor.stride()),
        offset=int(tensor.storage_offset()),
        dtype=str(tensor.dtype).removeprefix("torch."),
        is_contiguous=tensor.is_contiguous(),
    )


def _tuple(values: tuple[int, ...]) -> str:
    # (3,) for one element, like Python writes it.
    return f"({values[0]},)" if len(values) == 1 else str(values)


def storage_map(tensor: torch.Tensor) -> StorageMap:
    """Compute where each element of ``tensor`` lives in its storage.

    Args:
        tensor: A strided tensor on the CPU.

    Returns:
        The storage map, read from the tensor's own strides and offset.

    Raises:
        ValueError: If the tensor is not a plain strided CPU tensor (see
            :func:`storage_values`).

    Example:
        >>> t = torch.arange(6).reshape(2, 3).T
        >>> m = storage_map(t)
        >>> m.strides, m.address(2, 1)
        ((1, 3), 5)
    """
    _check_plain_strided(tensor)
    shape = tuple(int(n) for n in tensor.shape)
    strides = tuple(int(s) for s in tensor.stride())
    offset = int(tensor.storage_offset())
    addresses = tuple(
        (index, offset + sum(i * s for i, s in zip(index, strides, strict=True)))
        for index in itertools.product(*(range(n) for n in shape))
    )
    return StorageMap(
        shape=shape,
        strides=strides,
        offset=offset,
        element_size=tensor.element_size(),
        storage_size=tensor.untyped_storage().nbytes() // tensor.element_size(),
        addresses=addresses,
        is_contiguous=tensor.is_contiguous(),
    )


def storage_values(tensor: torch.Tensor) -> torch.Tensor:
    """Return the whole storage behind ``tensor`` as a 1-D tensor of its dtype.

    The result shares memory with ``tensor``: element ``a`` of the result is
    storage address ``a``, so ``storage_values(t)[storage_map(t).address(*i)]``
    equals ``t[i]``.

    Raises:
        ValueError: If the tensor is not on the CPU, is not strided (sparse or
            other layouts), is quantized, or carries a lazy conjugate or
            negative bit, because then the storage does not hold the values
            the tensor shows.

    Example:
        >>> t = torch.arange(6).reshape(2, 3)[:, 1:]
        >>> storage_values(t)
        tensor([0, 1, 2, 3, 4, 5])
    """
    _check_plain_strided(tensor)
    size = tensor.untyped_storage().nbytes() // tensor.element_size()
    return tensor.as_strided((size,), (1,), 0)


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Return the strides a contiguous (row-major) tensor of ``shape`` has.

    Example:
        >>> contiguous_strides((2, 3, 4))
        (12, 4, 1)
    """
    strides: list[int] = []
    step = 1
    for n in reversed(tuple(shape)):
        strides.append(step)
        step *= max(int(n), 1)
    return tuple(reversed(strides))


def shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether two tensors read the same storage, as a view and its base do.

    Example:
        >>> t = torch.zeros(3, 4)
        >>> shares_storage(t, t.T), shares_storage(t, t.clone())
        (True, False)
    """
    return bool(a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr())


def _check_plain_strided(tensor: torch.Tensor) -> None:
    if tensor.layout != torch.strided:
        raise ValueError(f"only strided tensors have a storage map; got layout {tensor.layout}")
    if tensor.device.type != "cpu":
        raise ValueError(f"the tensor is on {tensor.device}; move it to the CPU with .cpu() first")
    if tensor.is_quantized:
        raise ValueError("quantized tensors are not supported; dequantize first")
    if tensor.is_conj() or tensor.is_neg():
        raise ValueError(
            "the tensor is a lazy conjugate or negative view, so its storage does not hold "
            "the values it shows; call .resolve_conj().resolve_neg() first"
        )
