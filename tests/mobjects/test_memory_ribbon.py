import numpy as np
import pytest
import torch
from manim import Animation

from manim_torch import MemoryRibbon, Theme
from manim_torch.core.format import fmt
from manim_torch.core.storage import storage_values


def close(a, b):
    return np.allclose(a, b, atol=1e-6)


def test_ribbon_shows_the_whole_storage_in_address_order():
    t = torch.arange(6.0).reshape(2, 3)[:, 1:]
    ribbon = MemoryRibbon(t)
    values = storage_values(t)
    assert len(ribbon.cells) == 6
    for address, cell in enumerate(ribbon.cells):
        assert cell.address == address
        assert cell.label.text == fmt(values[address])
        assert cell.address_label.text == str(address)
    assert ribbon.cell(1).square.get_center()[0] > ribbon.cell(0).square.get_center()[0]


def test_ribbon_dims_the_cells_a_view_skips():
    ribbon = MemoryRibbon(torch.arange(6)[1::2])
    assert ribbon.used_addresses == (1, 3, 5)
    assert ribbon.cell(0).label.get_fill_opacity() < ribbon.cell(1).label.get_fill_opacity()


def test_pointer_starts_at_the_offset_and_moves():
    ribbon = MemoryRibbon(torch.arange(6)[2:])
    assert close(ribbon.pointer.get_end()[0], ribbon.cell(2).square.get_center()[0])
    assert isinstance(ribbon.pointer_to(4), Animation)


def test_ribbon_errors():
    with pytest.raises(TypeError):
        MemoryRibbon([1, 2, 3])
    with pytest.raises(ValueError, match="at most 64"):
        MemoryRibbon(torch.zeros(100))
    with pytest.raises(ValueError, match="empty"):
        MemoryRibbon(torch.zeros(0))
    with pytest.raises(ValueError, match="outside the storage"):
        MemoryRibbon(torch.zeros(3)).cell(3)


def test_ribbon_size_limit_comes_from_the_theme():
    assert len(MemoryRibbon(torch.zeros(100), theme=Theme(max_cells=100)).cells) == 100
