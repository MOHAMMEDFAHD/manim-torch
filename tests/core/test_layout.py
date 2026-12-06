import math

import pytest
import torch
from hypothesis import given
from strategies import shapes

from manim_torch.core.layout import grid_layout, normalize_index


def test_rank_0_is_one_cell_at_the_origin():
    layout = grid_layout(torch.tensor(5.0))
    assert layout.shape == ()
    assert [(c.slice, c.block, c.row, c.col) for c in layout.cells] == [(0, 0, 0, 0)]
    assert layout.cell().index == ()


def test_rank_1_is_one_row():
    layout = grid_layout((4,))
    assert [(c.row, c.col) for c in layout.cells] == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_rank_2_rows_and_columns():
    layout = grid_layout(torch.zeros(2, 3))
    c = layout.cell(1, 2)
    assert (c.slice, c.block, c.row, c.col) == (0, 0, 1, 2)
    assert (layout.n_rows, layout.n_cols) == (2, 3)


def test_rank_4_leading_dimension_becomes_slices():
    layout = grid_layout((2, 3, 4, 5))
    c = layout.cell(1, 2, 3, 4)
    assert (c.slice, c.block, c.row, c.col) == (1, 2, 3, 4)
    assert (layout.n_slices, layout.n_blocks) == (2, 3)


def test_rank_5_slices_are_counted_in_row_major_order():
    layout = grid_layout((2, 3, 1, 1, 1))
    assert layout.cell(1, 2, 0, 0, 0).slice == 5
    assert layout.n_slices == 6


def test_negative_index_counts_from_the_end():
    assert grid_layout((3, 4)).cell(-1, -1).index == (2, 3)


@pytest.mark.parametrize("index", [(3, 0), (0, -5), (0,), (0, 0, 0)])
def test_bad_index_raises(index):
    with pytest.raises(ValueError):
        grid_layout((3, 4)).cell(*index)


def test_negative_size_raises():
    with pytest.raises(ValueError, match="zero or positive"):
        grid_layout((2, -1))


def test_normalize_index():
    assert normalize_index((-1, 0), (3, 4)) == (2, 0)


@given(shapes())
def test_cells_follow_pytorch_row_major_order(shape):
    numbered = torch.arange(math.prod(shape)).reshape(shape)
    layout = grid_layout(shape)
    assert len(layout.cells) == numbered.numel()
    for k, cell in enumerate(layout.cells):
        assert numbered[cell.index].item() == k
        assert layout.cell(*cell.index) is cell


@given(shapes())
def test_positions_are_unique(shape):
    layout = grid_layout(shape)
    positions = {(c.slice, c.block, c.row, c.col) for c in layout.cells}
    assert len(positions) == len(layout.cells)


def test_rank_property():
    assert grid_layout((2, 3, 4)).rank == 3
