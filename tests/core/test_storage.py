import pytest
import torch
from hypothesis import given
from strategies import shapes, strided_views

from manim_torch.core.storage import (
    contiguous_strides,
    shares_storage,
    storage_map,
    storage_values,
    summarize_layout,
)


def test_transpose_reads_the_same_storage_with_swapped_strides():
    t = torch.arange(6).reshape(2, 3)
    m = storage_map(t.T)
    assert m.shape == (3, 2)
    assert m.strides == (1, 3)
    assert m.offset == 0
    assert m.address(2, 1) == 5
    assert not m.is_contiguous
    assert m.is_one_to_one


def test_slice_with_step_moves_the_offset_and_scales_the_stride():
    t = torch.arange(12).reshape(3, 4)
    m = storage_map(t[1:, ::2])
    assert (m.offset, m.strides) == (4, (4, 2))
    assert m.used_addresses == (4, 6, 8, 10)


def test_expand_reuses_storage_cells():
    t = torch.tensor([[10.0], [20.0]]).expand(2, 3)
    m = storage_map(t)
    assert m.strides == (1, 0)
    assert not m.is_one_to_one
    assert m.elements_at(0) == ((0, 0), (0, 1), (0, 2))
    assert m.elements_at(5) == ()


def test_storage_size_counts_elements_not_bytes():
    t = torch.zeros(5, dtype=torch.float64)
    m = storage_map(t[2:])
    assert (m.storage_size, m.element_size) == (5, 8)


def test_storage_values_share_memory_with_the_tensor():
    t = torch.arange(6.0).reshape(2, 3)
    values = storage_values(t[:, 1:])
    t[0, 0] = 99.0
    assert values[0].item() == 99.0


def test_rank_0_tensor():
    t = torch.arange(5)[3]
    m = storage_map(t)
    assert (m.shape, m.address()) == ((), 3)


def test_zero_size_tensor_has_no_addresses():
    m = storage_map(torch.zeros(2, 0))
    assert m.addresses == ()
    assert m.is_one_to_one


@pytest.mark.parametrize(
    ("tensor", "message"),
    [
        (torch.zeros(2, device="meta"), "CPU"),
        (torch.eye(2).to_sparse(), "strided"),
        (torch.tensor([1 + 2j]).conj(), "conjugate"),
    ],
)
def test_unsupported_tensors_raise(tensor, message):
    with pytest.raises(ValueError, match=message):
        storage_map(tensor)
    with pytest.raises(ValueError, match=message):
        storage_values(tensor)


# PyTorch 2.15 deprecates creating quantized tensors, but they can still reach
# the library from older code, so the check stays and is tested here.
@pytest.mark.filterwarnings("ignore:torch.quantize_per_tensor:UserWarning")
def test_quantized_tensors_raise():
    tensor = torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.quint8)
    with pytest.raises(ValueError, match="quantized"):
        storage_map(tensor)


def test_shares_storage():
    t = torch.zeros(3, 4)
    assert shares_storage(t, t.T)
    assert shares_storage(t, t[1:])
    assert not shares_storage(t, t.clone())


@given(strided_views())
def test_every_element_is_found_at_its_storage_address(base_and_view):
    base, view = base_and_view
    m = storage_map(view)
    values = storage_values(view)
    assert m.strides == view.stride()
    assert m.offset == view.storage_offset()
    assert m.is_contiguous == view.is_contiguous()
    assert m.storage_size == base.numel()
    assert len(m.addresses) == view.numel()
    for index, address in m.addresses:
        assert address == m.address(*index)
        assert values[address].item() == view[index].item()


@given(strided_views())
def test_one_to_one_matches_a_direct_count(base_and_view):
    _, view = base_and_view
    m = storage_map(view)
    distinct = {a for _, a in m.addresses}
    assert m.is_one_to_one == (len(distinct) == view.numel())
    stretched = any(n > 1 and s == 0 for n, s in zip(view.shape, view.stride(), strict=True))
    if stretched:
        assert not m.is_one_to_one


@given(shapes())
def test_contiguous_strides_match_pytorch(shape):
    assert contiguous_strides(shape) == torch.empty(shape).stride()


def test_summary_of_a_transposed_slice():
    t = torch.arange(12, dtype=torch.int32).reshape(3, 4)[1:].T
    summary = summarize_layout(t)
    assert summary.shape == (4, 2)
    assert summary.strides == (1, 4)
    assert summary.offset == 4
    assert summary.dtype == "int32"
    assert not summary.is_contiguous


def test_summary_text_writes_one_element_tuples_like_python():
    assert "shape (5,)   stride (1,)" in summarize_layout(torch.zeros(5)).text()
    assert "shape ()" in summarize_layout(torch.tensor(1.0)).text()


@given(strided_views())
def test_summary_matches_pytorch(base_and_view):
    _, view = base_and_view
    summary = summarize_layout(view)
    assert summary.shape == tuple(view.shape)
    assert summary.strides == view.stride()
    assert summary.offset == view.storage_offset()
    assert summary.is_contiguous == view.is_contiguous()
