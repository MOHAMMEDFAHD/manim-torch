import math

import numpy as np
import pytest
import torch
from d02_directional import DirectionalFilm, U, d02_numbers
from manim import tempconfig
from PIL import Image


def test_partials_and_the_slice_along_u():
    n = d02_numbers()
    assert n["grad"].tolist() == [8.0, 3.0]
    assert torch.equal(n["grad"], n["grad_reverse"])
    assert (n["dx"], n["dy"]) == (8.0, 3.0)
    assert n["du"] == pytest.approx(7.2)
    assert n["dot"] == pytest.approx(n["du"])
    assert n["u_length"] == pytest.approx(1.0)
    assert n["double"] == pytest.approx(2 * n["du"])


def test_steepest_direction_is_the_gradient():
    n = d02_numbers()
    assert n["grad_norm"] == pytest.approx(math.hypot(8, 3))
    assert n["top_slope"] == pytest.approx(n["grad_norm"], rel=1e-3)
    assert abs(n["top_angle"] - n["grad_angle"]) <= 1.0  # the wave is sampled every degree
    assert n["top_slope"] > max(n["dx"], n["dy"])
    # The wave is ∇f · u for every u.
    g = n["grad"]
    expected = g[0] * torch.cos(n["thetas"]) + g[1] * torch.sin(n["thetas"])
    assert torch.allclose(n["wave"], expected, atol=1e-5)


def test_the_corner_breaks_the_formula():
    n = d02_numbers()
    assert n["kink_right"] == pytest.approx(1.0)
    assert n["kink_left"] == pytest.approx(1.0)
    assert n["kink_grad"].tolist() == [0.0, 0.0]
    assert n["kink_jvp"] == 0.0


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = DirectionalFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any("∂f/∂x = 2x + 3y = 8." in w for w in words)
    assert any(f"u = ({U[0]}, {U[1]}) the slope is 7.2" in w for w in words)
    assert any("∇f · u = 7.2. The same slope." in w for w in words)
    assert any("|∇f| = 8.54" in w for w in words)
    times = [t for t, _ in film.captions]
    assert times == sorted(times)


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
            DirectionalFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
