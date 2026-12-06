import numpy as np
import pytest
import torch
from l13_eigen import EigenFilm, gradient_size, l13_numbers
from manim import tempconfig
from PIL import Image


def test_numbers_come_from_pytorch():
    n = l13_numbers()
    w = torch.linalg.eigvalsh(n["a"].double())
    assert torch.equal(n["eigen"].values, w)
    assert torch.allclose(n["diagonal"], torch.diag(w), atol=1e-12)
    assert n["trace"].item() == w.sum().item() == 4.0
    assert n["det"].item() == pytest.approx(w.prod().item())
    assert n["stay"] == [2, 6, 10, 14]
    assert n["rotation_stay"] == []
    assert n["rotation_eigen"].values.tolist() == [1j, -1j]
    assert n["rotation_angle"] == 90.0


def test_eigh_gradient_grows_as_the_gap_shrinks():
    sizes = [size for _, size in l13_numbers()["gaps"]]
    assert sizes[0] < sizes[1] < sizes[2]
    # the size times the gap stays the same: it goes like 1 / gap
    products = [gap * gradient_size(gap) for gap in (0.2, 0.02, 0.002)]
    assert np.allclose(products, products[0], rtol=1e-6)


def test_film_runs_and_says_what_pytorch_computed():
    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        film = EigenFilm()
        film.render()
    words = " ".join(w for _, w in film.captions)
    assert film.poster is not None
    assert "4 arrows stayed on their lines" in words
    assert "λ = 3" in words
    assert "1 + 3 = 4" in words
    assert "0+1i and 0-1i" in words
    assert "it is 250" in words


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
            EigenFilm().render()
        frames.append(np.asarray(Image.open(next((tmp_path / str(run)).rglob("*.png")))))
    assert np.array_equal(frames[0], frames[1])
