import numpy as np
import pytest
import torch
from manim import Animation

from manim_torch import MemoryRibbon, TensorGrid, ViewLink
from manim_torch.core.storage import storage_map


def close(a, b):
    return np.allclose(a, b, atol=1e-6)


def test_each_wire_goes_from_its_cell_to_its_storage_cell():
    t = torch.arange(6).reshape(2, 3)
    grid, ribbon = TensorGrid(t.T), MemoryRibbon(t)
    link = ViewLink(grid, ribbon)
    pairs = storage_map(t.T).addresses
    assert len(link.wires) == len(pairs)
    for wire, (index, address) in zip(link.wires, pairs, strict=True):
        line = wire[0]
        assert close(line.get_start()[0], grid.cell(*index).square.get_center()[0])
        assert close(line.get_end(), ribbon.cell(address).square.get_top())


def test_expanded_views_send_several_wires_to_one_cell():
    base = torch.tensor([10.0, 20.0])
    view = base.unsqueeze(1).expand(2, 3)
    link = ViewLink(TensorGrid(view), MemoryRibbon(base))
    ends = [tuple(np.round(w[0].get_end(), 6)) for w in link.wires]
    assert len(set(ends)) == 2


def test_link_refuses_unrelated_storage():
    with pytest.raises(ValueError, match="share the ribbon's storage"):
        ViewLink(TensorGrid(torch.zeros(2)), MemoryRibbon(torch.zeros(2)))


def test_rewire_follows_another_view():
    t = torch.arange(6).reshape(2, 3)
    link = ViewLink(TensorGrid(t), MemoryRibbon(t))
    new_grid = TensorGrid(t.T)
    assert isinstance(link.rewire(new_grid), Animation)
    assert link.tensor is new_grid.tensor
    with pytest.raises(ValueError):
        link.rewire(TensorGrid(torch.zeros(2)))
