"""Hypothesis strategies shared by the core tests."""

from hypothesis import strategies as st


def shapes(min_rank: int = 0, max_rank: int = 4, max_size: int = 4, min_size: int = 0):
    """Tensor shapes with small sizes, including zero-size dimensions."""
    return st.lists(
        st.integers(min_value=min_size, max_value=max_size), min_size=min_rank, max_size=max_rank
    ).map(tuple)
