import numpy as np
import torch
from l03_linear_map import BIAS, LinearMapFilm, l03_numbers
from manim import tempconfig
from PIL import Image


def test_numbers_come_from_pytorch():
    n = l03_numbers()
    assert torch.equal(n["a_at_x"], n["a"] @ n["x"])
    assert n["sum"].total.tolist() == [3.0, 1.0]
    assert [c.tolist() for c in n["map"].columns] == [[2.0, 0.0], [1.0, 1.0]]
    rotation, info, angle = n["rotation"]
    assert angle == 90.0
    assert info.det == torch.linalg.det(rotation).item() == 1.0
    assert n["scaling"][1].det == 0.75
    assert n["projection"][1].rank == 1


def test_linearity_composition_and_bias():
    n = l03_numbers()
    assert torch.allclose(n["linear_left"], n["linear_right"])
    assert n["linear_left"].tolist() == [6.0, 8.0]
    rotation = n["rotation"][0]
    assert torch.equal(n["product"], n["a"] @ rotation)
    assert not torch.equal(n["product"], n["reverse"])
    # Two bias-free layers, B then A, equal the one matrix A @ B.
    assert torch.allclose(n["stacked"], n["product"] @ n["x"])
    # With a bias, zero does not stay at zero.
    assert n["origin_image"].tolist() == BIAS
    assert torch.allclose(n["layer_x"], n["a"] @ n["x"] + torch.tensor(BIAS))


def test_projection_sends_both_basis_vectors_to_one_point():
    n = l03_numbers()
    assert torch.equal(n["p_i"], n["p_j"])
    assert torch.linalg.matrix_rank(n["projection"][0]).item() == 1


def test_film_runs_and_says_what_pytorch_computed():
    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        film = LinearMapFilm()
        film.render()
    words = " ".join(w for _, w in film.captions)
    assert film.poster is not None
    assert "= (3, 1). That is A @ x." in words
    assert "rotation by 90 degrees. det = 1" in words
    assert "The rank is 1" in words
    assert "both sides give (6, 8)" in words
    assert "it goes to (1, -0.5)" in words
    # the plane ends squashed by the projection, which can't be undone
    assert film.total_matrix.tolist() == l03_numbers()["projection"][1].matrix.tolist()


def test_last_frame_is_the_same_every_time(tmp_path):
    frames = []
    for run in range(2):
        settings = {
            "media_dir": str(tmp_path / str(run)),
            "quality": "low_quality",
            "save_last_frame": True,
            "write_to_movie": False,
            "disable_caching": True,
            "verbosity": "ERROR",
        }
        with tempconfig(settings):
            LinearMapFilm().render()
        frames.append(np.asarray(Image.open(next((tmp_path / str(run)).rglob("*.png")))))
    assert np.array_equal(frames[0], frames[1])
