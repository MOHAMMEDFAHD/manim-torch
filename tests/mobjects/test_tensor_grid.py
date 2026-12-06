import numpy as np
import pytest
import torch
from manim import Animation, Create, Scene, tempconfig

from manim_torch import TensorGrid, Theme
from manim_torch.core.format import fmt


def centre(grid, *index):
    return grid.cell(*index).square.get_center()


def test_one_cell_per_element_with_values_from_fmt():
    t = torch.arange(6.0).reshape(2, 3) / 7
    grid = TensorGrid(t)
    assert len(grid.cells) == 6
    for cell in grid.cells:
        assert grid.text(*cell.index) == fmt(t[cell.index])
        assert cell.label.text == fmt(t[cell.index])


def test_columns_run_right_and_rows_run_down():
    grid = TensorGrid(torch.zeros(2, 3))
    assert centre(grid, 0, 1)[0] > centre(grid, 0, 0)[0]
    assert centre(grid, 1, 0)[1] < centre(grid, 0, 0)[1]


def test_deeper_layers_sit_up_right_and_behind():
    grid = TensorGrid(torch.zeros(2, 2, 2))
    front, back = grid.cell(0, 0, 0), grid.cell(1, 0, 0)
    assert back.square.get_center()[0] > front.square.get_center()[0]
    assert back.square.get_center()[1] > front.square.get_center()[1]
    assert back.z_index < front.z_index
    assert front.label.get_fill_opacity() == 1
    assert back.label.get_fill_opacity() == 0


def test_rank_5_slices_sit_left_to_right():
    grid = TensorGrid(torch.zeros(2, 1, 1, 2, 2))
    assert centre(grid, 1, 0, 0, 0, 0)[0] > centre(grid, 0, 0, 0, 0, 1)[0]


def test_rank_0_and_rank_1():
    assert TensorGrid(torch.tensor(3.5)).text() == "3.5"
    assert len(TensorGrid(torch.arange(4)).cells) == 4


def test_dtypes_are_shown_as_pytorch_holds_them():
    assert TensorGrid(torch.tensor([True, False])).text(0) == "True"
    assert TensorGrid(torch.tensor([2 - 0.5j])).text(0) == "2-0.5i"
    assert TensorGrid(torch.tensor([7], dtype=torch.int16)).text(0) == "7"


def test_large_tensors_become_a_heat_map_with_a_caption():
    grid = TensorGrid(torch.linspace(-1, 1, 100).reshape(10, 10))
    assert grid.is_heat_map
    assert all(c.label is None for c in grid.cells)
    assert "heat map" in grid.caption.original_text
    assert grid.cell(0, 0).square.get_fill_color() != grid.cell(9, 9).square.get_fill_color()


def test_max_cells_comes_from_the_theme():
    assert not TensorGrid(torch.zeros(10, 10), theme=Theme(max_cells=100)).is_heat_map


def test_grid_is_centred():
    assert np.allclose(TensorGrid(torch.zeros(3, 5)).get_center(), 0, atol=1e-6)


def test_cell_lookup_and_errors():
    grid = TensorGrid(torch.zeros(3, 4))
    assert grid.cell(-1, -1).index == (2, 3)
    with pytest.raises(ValueError):
        grid.cell(3, 0)


def test_rejects_non_tensors_and_empty_tensors():
    with pytest.raises(TypeError, match=r"torch\.tensor"):
        TensorGrid([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="no elements"):
        TensorGrid(torch.zeros(2, 0))


@pytest.mark.parametrize(("shape", "count"), [((), 0), ((4,), 1), ((2, 3), 2), ((2, 2, 2, 2), 3)])
def test_axis_arrows(shape, count):
    assert len(TensorGrid(torch.zeros(shape)).axis_arrows()) == count


def test_update_values():
    grid = TensorGrid(torch.zeros(2, 2))
    assert isinstance(grid.update_values(torch.full((2, 2), 0.5)), Animation)
    assert grid.text(1, 1) == "0.5"
    with pytest.raises(ValueError, match="shape"):
        grid.update_values(torch.zeros(3))
    with pytest.raises(TypeError):
        grid.update_values([[1, 2], [3, 4]])


def test_highlight_returns_an_animation():
    assert isinstance(TensorGrid(torch.zeros(2)).highlight(1), Animation)


def test_a_scene_using_every_method_runs():
    class Demo(Scene):
        def construct(self):
            grid = TensorGrid(torch.arange(6.0).reshape(2, 3))
            self.play(Create(grid))
            self.add(grid.axis_arrows())
            self.play(grid.highlight(1, 2))
            self.play(grid.update_values(torch.ones(2, 3)))
            blank = TensorGrid(torch.zeros(2, 3), show_values=False)
            self.play(blank.update_values(torch.ones(2, 3)))
            heat = TensorGrid(torch.linspace(-1, 1, 100).reshape(10, 10))
            self.play(heat.update_values(torch.zeros(10, 10)))

    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        Demo().render()


def test_side_by_side_layers_show_every_number_in_a_row():
    grid = TensorGrid(torch.arange(24).reshape(2, 3, 4), layers="side_by_side")
    first, second = grid.cell(0, 0, 3), grid.cell(1, 0, 0)
    assert second.square.get_center()[0] > first.square.get_center()[0]
    assert np.isclose(second.square.get_center()[1], first.square.get_center()[1])
    assert second.label.get_fill_opacity() == 1
    assert grid.text(1, 2, 3) == "23"
    assert len(grid.axis_arrows()) == 3


def test_layers_must_be_a_known_choice():
    with pytest.raises(ValueError, match="layers"):
        TensorGrid(torch.zeros(2, 2, 2), layers="diagonal")


def test_repeated_cells_are_the_stride_zero_copies():
    grid = TensorGrid(torch.tensor([10.0, 20.0, 30.0]).expand(4, 3))
    repeats = {cell.index for cell in grid.repeated_cells()}
    assert repeats == {(r, c) for r in range(1, 4) for c in range(3)}
    assert TensorGrid(torch.zeros(2, 3)).repeated_cells() == []


def test_repeated_cells_follow_the_storage_not_the_shape():
    column = torch.tensor([[1.0], [2.0]]).expand(2, 3)
    assert {c.index for c in TensorGrid(column).repeated_cells()} == {
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
    }
