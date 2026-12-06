import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from manim_torch.core.linear_map import column_sum, inverse_2d, linear_map_2d

entries = st.floats(-5, 5, allow_nan=False).map(lambda v: round(v, 2))
matrices = st.lists(entries, min_size=4, max_size=4).map(
    lambda v: torch.tensor(v, dtype=torch.float64).reshape(2, 2)
)
vectors = st.lists(entries, min_size=2, max_size=2).map(
    lambda v: torch.tensor(v, dtype=torch.float64)
)


def test_columns_are_where_the_basis_vectors_land():
    a = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
    m = linear_map_2d(a)
    e1, e2 = torch.eye(2, dtype=torch.float64)
    assert torch.equal(m.columns[0], m.matrix @ e1)
    assert torch.equal(m.columns[1], m.matrix @ e2)
    assert m.matrix.dtype == torch.float64


def test_det_and_rank_of_the_film_matrices():
    shear = linear_map_2d(torch.tensor([[2.0, 1.0], [0.0, 1.0]]))
    rotation = linear_map_2d(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
    projection = linear_map_2d(torch.tensor([[1.0, 1.0], [0.5, 0.5]]))
    assert (shear.det, shear.rank) == (2.0, 2)
    assert (rotation.det, rotation.rank) == (1.0, 2)
    assert projection.rank == 1
    assert abs(projection.det) < 1e-12


def test_integer_matrices_and_grad_tensors_are_accepted():
    a = torch.tensor([[1, 2], [3, 4]])
    assert linear_map_2d(a).matrix.dtype == torch.float64
    w = torch.eye(2, requires_grad=True)
    assert not linear_map_2d(w * 2).matrix.requires_grad


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (torch.ones(3, 3), "2 x 2"),
        (torch.ones(2), "2 x 2"),
        (torch.ones(2, 2, dtype=torch.complex64), "real"),
        (torch.tensor([[1.0, float("nan")], [0.0, 1.0]]), "nan"),
    ],
)
def test_bad_matrices_raise(bad, message):
    with pytest.raises(ValueError, match=message):
        linear_map_2d(bad)


def test_non_tensors_raise():
    with pytest.raises(TypeError, match="a torch"):
        linear_map_2d([[1.0, 0.0], [0.0, 1.0]])


def test_bad_vectors_raise():
    with pytest.raises(ValueError, match="shape"):
        column_sum(torch.eye(2), torch.ones(3))


def test_a_squashed_plane_cannot_be_undone():
    with pytest.raises(ValueError, match="rank 1"):
        inverse_2d(torch.tensor([[1.0, 1.0], [0.5, 0.5]]))


@given(matrices, vectors)
def test_scaled_columns_add_up_to_a_matmul(a, x):
    s = column_sum(a, x)
    assert torch.equal(s.total, a @ x)
    assert torch.allclose(s.parts[0] + s.parts[1], a @ x)


@given(matrices)
def test_det_and_rank_match_pytorch(a):
    m = linear_map_2d(a)
    assert m.det == torch.linalg.det(a).item()
    assert m.rank == torch.linalg.matrix_rank(a).item()


@given(matrices)
def test_inverse_undoes_the_map(a):
    if linear_map_2d(a).rank < 2:
        with pytest.raises(ValueError):
            inverse_2d(a)
    else:
        assert torch.allclose(inverse_2d(a) @ a, torch.eye(2, dtype=torch.float64), atol=1e-6)
