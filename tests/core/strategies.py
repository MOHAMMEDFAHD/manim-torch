"""Hypothesis strategies shared by the core tests."""

from hypothesis import strategies as st


def shapes(min_rank: int = 0, max_rank: int = 4, max_size: int = 4, min_size: int = 0):
    """Tensor shapes with small sizes, including zero-size dimensions."""
    return st.lists(
        st.integers(min_value=min_size, max_value=max_size), min_size=min_rank, max_size=max_rank
    ).map(tuple)


@st.composite
def strided_views(draw, max_rank: int = 4, max_size: int = 4):
    """A contiguous base tensor and a random view of it.

    The view is built from permutes, slices with steps (including negative
    starts) and expands of size-1 dimensions, so its strides, offset and
    overlap vary the way real code makes them vary.
    """
    import torch

    shape = draw(shapes(min_rank=1, max_rank=max_rank, max_size=max_size, min_size=1))
    base = torch.arange(1, 1 + _prod(shape), dtype=torch.float64).reshape(shape)
    view = base
    for _ in range(draw(st.integers(0, 3))):
        kind = draw(st.sampled_from(["permute", "slice", "expand"]))
        if kind == "permute":
            view = view.permute(*draw(st.permutations(range(view.dim()))))
        elif kind == "slice":
            dim = draw(st.integers(0, view.dim() - 1))
            n = view.shape[dim]
            start = draw(st.integers(0, max(n - 1, 0)))
            step = draw(st.integers(1, 3))
            index = [slice(None)] * view.dim()
            index[dim] = slice(start, None, step)
            view = view[tuple(index)]
        else:
            ones = [d for d, n in enumerate(view.shape) if n == 1]
            if ones:
                dim = draw(st.sampled_from(ones))
                target = list(view.shape)
                target[dim] = draw(st.integers(2, 4))
                view = view.expand(*target)
    return base, view


def _prod(shape):
    out = 1
    for n in shape:
        out *= n
    return out


@st.composite
def broadcastable_shapes(draw, n: int = 2, max_rank: int = 4, max_size: int = 4):
    """``n`` shapes that broadcast together: each drops leading dimensions of a
    common result shape and turns some sizes into 1."""
    result = draw(shapes(min_rank=0, max_rank=max_rank, max_size=max_size))
    out = []
    for _ in range(n):
        keep = draw(st.integers(0, len(result)))
        tail = result[len(result) - keep :]
        out.append(tuple(1 if draw(st.booleans()) else size for size in tail))
    return out
