import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from strategies import shapes

from manim_torch.core.reduce import reduction_plan


def test_sum_along_rows():
    plan = reduction_plan(torch.zeros(2, 3), dim=1)
    assert plan.output_shape == (2,)
    assert plan.dims == (1,)
    assert plan.group(0).input_indices == ((0, 0), (0, 1), (0, 2))
    assert plan.group(1).output_index == (1,)


def test_keepdim_keeps_size_one_dimensions():
    plan = reduction_plan((2, 3), dim=0, keepdim=True)
    assert plan.output_shape == (1, 3)
    assert plan.group(0, 2).input_indices == ((0, 2), (1, 2))


def test_all_dimensions():
    plan = reduction_plan((2, 2))
    assert plan.output_shape == ()
    assert len(plan.groups) == 1
    assert len(plan.group().input_indices) == 4


def test_empty_dim_reduces_everything_as_pytorch_does():
    assert reduction_plan((2, 3), dim=()).output_shape == tuple(torch.zeros(2, 3).sum(dim=()).shape)


def test_negative_and_several_dims():
    plan = reduction_plan((2, 3, 4), dim=(-1, 0))
    assert plan.dims == (0, 2)
    assert plan.output_shape == (3,)


@pytest.mark.parametrize(
    ("shape", "dim", "message"),
    [
        ((2, 3), 2, "out of range"),
        ((2, 3), (0, -2), "repeated"),
        ((), 0, "no dimension"),
        ((2, -1), 0, "zero or positive"),
    ],
)
def test_bad_dims_raise(shape, dim, message):
    with pytest.raises(ValueError, match=message):
        reduction_plan(shape, dim=dim)


@st.composite
def shape_and_dims(draw, min_size=0):
    shape = draw(shapes(min_rank=1, max_rank=4, max_size=3, min_size=min_size))
    dims = draw(
        st.lists(st.integers(-len(shape), len(shape) - 1), unique_by=lambda d: d % len(shape))
    )
    use = draw(st.sampled_from(["list", "int", "none"]))
    if use == "none":
        dims = None
    elif use == "int" and dims:
        dims = dims[0]
    return shape, dims, draw(st.booleans())


def _apply(plan, t, op):
    out = torch.empty(plan.output_shape, dtype=t.dtype)
    for group in plan.groups:
        values = (
            torch.stack([t[i] for i in group.input_indices])
            if group.input_indices
            else t.new_empty(0)
        )
        out[group.output_index] = op(values)
    return out


@given(shape_and_dims(), st.integers(0, 2**32 - 1))
def test_plan_reproduces_torch_sum(case, seed):
    shape, dims, keepdim = case
    t = torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    plan = reduction_plan(t, dim=dims, keepdim=keepdim)
    expected = t.sum(dim=dims, keepdim=keepdim)
    assert plan.output_shape == tuple(expected.shape)
    torch.testing.assert_close(_apply(plan, t, torch.sum), expected)


@given(shape_and_dims(min_size=1), st.integers(0, 2**32 - 1))
def test_plan_reproduces_torch_amax(case, seed):
    shape, dims, keepdim = case
    t = torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    plan = reduction_plan(t, dim=dims, keepdim=keepdim)
    expected = t.amax(dim=() if dims is None else dims, keepdim=keepdim)
    assert plan.output_shape == tuple(expected.shape)
    torch.testing.assert_close(_apply(plan, t, torch.amax), expected)


@given(shape_and_dims())
def test_every_input_element_lands_in_exactly_one_group(case):
    shape, dims, keepdim = case
    plan = reduction_plan(shape, dim=dims, keepdim=keepdim)
    seen = [i for g in plan.groups for i in g.input_indices]
    assert len(seen) == len(set(seen))
    if all(n > 0 for n in shape):
        assert len(seen) == torch.zeros(shape).numel()
