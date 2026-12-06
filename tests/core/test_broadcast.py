import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from strategies import broadcastable_shapes, shapes, strided_views

from manim_torch.core.broadcast import (
    AxisRole,
    broadcast_plan,
    expanded_strides,
    stride_zero_axes,
)


def test_column_plus_row():
    plan = broadcast_plan(torch.zeros(3, 1), torch.zeros(4))
    assert plan.result == (3, 4)
    col, row = plan.operands
    assert col.padded == (3, 1)
    assert col.roles == (AxisRole.MATCH, AxisRole.STRETCHED)
    assert row.padded == (1, 4)
    assert row.roles == (AxisRole.ADDED, AxisRole.MATCH)


def test_size_one_broadcasts_to_size_zero():
    assert broadcast_plan((1, 3), (0, 3)).result == (0, 3)


def test_incompatible_shapes_name_the_dimension_and_sizes():
    with pytest.raises(ValueError, match=r"dimension -1 the sizes are 3 and 4"):
        broadcast_plan((2, 3), (4,))


def test_no_shapes_raises():
    with pytest.raises(ValueError, match="at least one shape"):
        broadcast_plan()


def test_negative_size_raises():
    with pytest.raises(ValueError, match="zero or positive"):
        broadcast_plan((2, -1))


def test_expanded_strides():
    assert expanded_strides(torch.zeros(3, 1), (2, 3, 4)) == (0, 1, 0)
    with pytest.raises(ValueError, match="can only be expanded if it is 1"):
        expanded_strides(torch.zeros(3), (4,))
    with pytest.raises(ValueError, match="fewer dimensions"):
        expanded_strides(torch.zeros(2, 3), (3,))


def test_stride_zero_axes():
    assert stride_zero_axes(torch.zeros(3, 1).expand(3, 4)) == (1,)
    assert stride_zero_axes(torch.zeros(3, 4)) == ()


@given(st.integers(1, 3).flatmap(lambda n: broadcastable_shapes(n=n)))
def test_result_matches_torch_broadcast_shapes(shape_list):
    plan = broadcast_plan(*shape_list)
    assert plan.result == tuple(torch.broadcast_shapes(*shape_list))
    for operand, shape in zip(plan.operands, shape_list, strict=True):
        assert operand.shape == shape
        assert len(operand.padded) == len(plan.result)
        for size, role, out in zip(operand.padded, operand.roles, plan.result, strict=True):
            if role is AxisRole.MATCH:
                assert size == out
            else:
                assert size == 1


@given(shapes(max_rank=3, max_size=3, min_size=1), shapes(max_rank=3, max_size=3, min_size=1))
def test_raises_exactly_when_torch_raises(a, b):
    try:
        expected = tuple(torch.broadcast_shapes(a, b))
    except RuntimeError:
        with pytest.raises(ValueError, match="cannot broadcast"):
            broadcast_plan(a, b)
    else:
        assert broadcast_plan(a, b).result == expected


@given(strided_views(), st.data())
def test_expanded_strides_match_torch_expand(base_and_view, data):
    _, view = base_and_view
    lead = data.draw(st.lists(st.integers(1, 3), max_size=2))
    target = [*lead] + [data.draw(st.integers(1, 3)) if n == 1 else n for n in view.shape]
    expected = view.expand(*target)
    assert expanded_strides(view, target) == expected.stride()
    assert stride_zero_axes(expected) == tuple(
        d
        for d, (n, s) in enumerate(zip(expected.shape, expected.stride(), strict=True))
        if n > 1 and s == 0
    )


@pytest.mark.parametrize(
    ("source", "target"),
    [((2,), (1, 2)), ((), (1, 1)), ((), (3, 1)), ((2,), (3, 1, 2)), ((3, 1), (1, 3, 4))],
)
def test_new_size_one_dimensions_follow_pytorch(source, target):
    t = torch.zeros(source)
    assert expanded_strides(t, target) == t.expand(*target).stride()


@given(shapes(max_rank=2, max_size=3, min_size=1), st.data())
def test_expanded_strides_of_any_shape_including_rank_0(shape, data):
    t = torch.zeros(shape)
    lead = data.draw(st.lists(st.integers(1, 3), max_size=2))
    target = [*lead] + [data.draw(st.integers(1, 3)) if n == 1 else n for n in shape]
    assert expanded_strides(t, target) == t.expand(target).stride()
