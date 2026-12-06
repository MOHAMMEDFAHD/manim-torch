import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from manim_torch.core.eigen import eigen_2d, stays_on_line, unit_fan

entries = st.floats(-4, 4, allow_nan=False).map(lambda v: round(v, 1))
matrices = st.lists(entries, min_size=4, max_size=4).map(
    lambda v: torch.tensor(v, dtype=torch.float64).reshape(2, 2)
)


def test_symmetric_matrices_use_eigh():
    a = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    e = eigen_2d(a)
    w, q = torch.linalg.eigh(a.double())
    assert e.symmetric and e.real
    assert torch.equal(e.values, w)
    assert torch.equal(e.vectors, q)
    # perpendicular unit vectors
    assert torch.allclose(e.vectors.T @ e.vectors, torch.eye(2, dtype=torch.float64))


def test_a_rotation_has_complex_eigenvalues_and_no_real_vectors():
    e = eigen_2d(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
    assert not e.real and not e.symmetric
    assert e.vectors is None
    assert e.values.tolist() == [1j, -1j]


def test_real_eigenvalues_of_a_general_matrix():
    a = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
    e = eigen_2d(a)
    assert e.real and not e.symmetric
    assert sorted(e.values.tolist()) == [1.0, 2.0]
    assert torch.allclose(
        torch.linalg.vector_norm(e.vectors, dim=0), torch.ones(2, dtype=torch.float64)
    )


def test_trace_and_determinant_from_the_eigenvalues():
    a = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    e = eigen_2d(a)
    assert e.values.sum().item() == torch.trace(a).item()
    assert e.values.prod().item() == pytest.approx(torch.linalg.det(a).item())


def test_fan_and_its_errors():
    fan = unit_fan(16)
    assert fan.shape == (16, 2)
    assert torch.allclose(torch.linalg.vector_norm(fan, dim=1), torch.ones(16, dtype=torch.float64))
    with pytest.raises(ValueError, match="at least 1"):
        unit_fan(0)


def test_which_fan_vectors_stay():
    a = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    stay = [k for k, v in enumerate(unit_fan(16)) if stays_on_line(a, v)]
    assert stay == [2, 6, 10, 14]  # 45, 135, 225 and 315 degrees
    assert stays_on_line(torch.zeros(2, 2), torch.tensor([1.0, 0.0]))


@given(matrices)
def test_eigenpairs_satisfy_av_equals_lambda_v(a):
    e = eigen_2d(a)
    if e.real:
        for k in range(2):
            v = e.vectors[:, k]
            assert torch.allclose(a @ v, e.values[k] * v, atol=1e-6)
            assert stays_on_line(a, v, tol=1e-6)
    else:
        assert torch.allclose(e.values.sum().real, torch.trace(a), atol=1e-9)


@given(matrices)
def test_eigenvalues_match_eigvals(a):
    def ordered(values):
        return torch.tensor(sorted(values.tolist(), key=lambda z: (z.real, z.imag)))

    got = ordered(eigen_2d(a).values.to(torch.complex128))
    expected = ordered(torch.linalg.eigvals(a))
    assert torch.allclose(got, expected, atol=1e-6)
