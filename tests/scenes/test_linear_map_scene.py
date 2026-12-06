import numpy as np
import pytest
import torch
from manim import Dot, tempconfig

from manim_torch import TorchLinearMapScene, get_theme

DRY = {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}


def run(construct):
    class Probe(TorchLinearMapScene):
        def construct(self):
            construct(self)

    with tempconfig(DRY):
        scene = Probe()
        scene.render()
    return scene


def tip(arrow):
    return arrow.get_end()[:2]


def test_basis_vectors_land_on_the_columns():
    a = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
    seen = {}

    def construct(scene):
        x = scene.add_torch_vector(torch.tensor([1.0, 1.0]), animate=False)
        seen["info"] = scene.apply_torch_matrix(a)
        seen["i"], seen["j"] = (tip(v) for v in scene.basis_vectors)
        seen["x"] = tip(x)

    run(construct)
    assert np.allclose(seen["i"], a[:, 0])
    assert np.allclose(seen["j"], a[:, 1])
    assert np.allclose(seen["x"], a @ torch.tensor([1.0, 1.0]))
    assert seen["info"].det == 2.0


def test_undo_puts_the_plane_back():
    seen = {}

    def construct(scene):
        scene.apply_torch_matrix(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
        scene.apply_torch_matrix(torch.tensor([[1.5, 0.0], [0.0, 0.5]]))
        seen["two"] = scene.total_matrix.clone()
        scene.undo_last()
        scene.undo_last()
        seen["i"] = tip(scene.basis_vectors[0])
        seen["total"] = scene.total_matrix

    run(construct)
    assert torch.allclose(seen["two"], torch.tensor([[0.0, -1.5], [0.5, 0.0]], dtype=torch.float64))
    assert torch.equal(seen["total"], torch.eye(2, dtype=torch.float64))
    assert np.allclose(seen["i"], [1.0, 0.0])


def test_carried_mobjects_follow_several_matrices():
    seen = {}

    def construct(scene):
        dot = Dot([1.0, 1.0, 0.0])
        scene.add(dot)
        scene.add_moving_mobject(dot)
        scene.apply_torch_matrix(torch.tensor([[2.0, 0.0], [0.0, 1.0]]))
        scene.apply_torch_matrix(torch.tensor([[1.0, 1.0], [0.0, 1.0]]))
        seen["dot"] = dot.get_center()[:2]
        seen["total"] = scene.total_matrix

    run(construct)
    assert np.allclose(seen["dot"], (seen["total"] @ torch.ones(2, dtype=torch.float64)).numpy())


def test_errors_are_clear():
    def nothing(scene):
        scene.undo_last()

    with pytest.raises(ValueError, match="nothing to undo"):
        run(nothing)

    def squash(scene):
        scene.apply_torch_matrix(torch.tensor([[1.0, 1.0], [0.5, 0.5]]))
        scene.undo_last()

    with pytest.raises(ValueError, match="rank 1"):
        run(squash)

    def wrong_size(scene):
        scene.apply_torch_matrix(torch.eye(3))

    with pytest.raises(ValueError, match="2 x 2"):
        run(wrong_size)

    for bad in (torch.ones(3), torch.ones(2, dtype=torch.complex64)):

        def bad_vector(scene, bad=bad):
            scene.add_torch_vector(bad)

        with pytest.raises(ValueError, match=r"shape|real"):
            run(bad_vector)


def test_matrix_columns_use_the_basis_colours():
    seen = {}

    def construct(scene):
        seen["grid"] = scene.matrix_mobject(torch.tensor([[2.0, 1.0], [0.0, 1.0]]))

    run(construct)
    grid, theme = seen["grid"], get_theme()
    for row in range(2):
        assert (
            grid.cell(row, 0).square.get_fill_color().to_hex().lower() == theme.i_hat_color.lower()
        )
        assert (
            grid.cell(row, 1).square.get_fill_color().to_hex().lower() == theme.j_hat_color.lower()
        )
    assert [grid.cell(0, c).label.text for c in range(2)] == ["2", "1"]


def test_eigen_lines_follow_eigh():
    a = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    seen = {}

    def construct(scene):
        seen["lines"] = scene.show_eigenvectors(a, length=5)

    run(construct)
    lines = seen["lines"]
    _, q = torch.linalg.eigh(a.double())
    assert [label[1].text for label in lines.labels] == ["λ=1", "λ=3"]  # Text drops spaces
    for k, span in enumerate(lines.spans):
        assert np.allclose(span.get_end()[:2], 5 * q[:, k].numpy(), atol=0.05)
        assert np.allclose(span.get_start()[:2], -5 * q[:, k].numpy(), atol=0.05)


def test_eigen_lines_stay_put_when_the_matrix_is_applied():
    a = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    seen = {}

    def construct(scene):
        lines = scene.show_eigenvectors(a)
        v = lines.eigen.vectors[:, 1]
        arrow = scene.add_torch_vector(v, animate=False)
        scene.apply_torch_matrix(a)
        tip_end = arrow.get_end()[:2]
        seen["cross"] = tip_end[0] * v[1].item() - tip_end[1] * v[0].item()
        seen["length"] = float(np.linalg.norm(tip_end))

    run(construct)
    assert abs(seen["cross"]) < 1e-6
    assert seen["length"] == pytest.approx(3.0)


def test_complex_eigenvalues_have_no_lines():
    def construct(scene):
        scene.show_eigenvectors(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))

    with pytest.raises(ValueError, match="complex"):
        run(construct)
