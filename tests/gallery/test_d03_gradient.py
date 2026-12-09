import math

import numpy as np
import pytest
import torch
from d03_gradient import GradientFilm, d03_numbers, f
from manim import tempconfig
from PIL import Image


def test_gradient_at_the_point():
    n = d03_numbers()
    assert n["grad"].tolist() == [2.0, 3.0]
    assert n["grad_norm"] == pytest.approx(math.hypot(2, 3))
    assert n["value"] == 3.125
    assert n["at_min"].tolist() == [0.0, 0.0]


def test_field_and_contours():
    n = d03_numbers()
    x, y = n["grid"][:, 0], n["grid"][:, 1]
    assert torch.allclose(n["field"], torch.stack([x, 4 * y], 1))
    assert n["on_level"] < 1e-5  # every contour point has f equal to its level
    assert n["tangent_slope"] == pytest.approx(0.0, abs=1e-6)


def test_minus_gradient_misses_the_minimum():
    n = d03_numbers()
    assert n["angle"] == pytest.approx(35.75, abs=0.01)


def test_backward_adds_and_refuses_non_scalars():
    n = d03_numbers()
    assert n["second"].tolist() == (2 * n["first"]).tolist()
    assert n["zeroed"].tolist() == [0.0, 0.0]
    assert "scalar outputs" in n["refused"]
    g, value = n["grad_and_value"]
    assert torch.equal(g, n["grad"]) and value == n["value"]


def test_descent_zigzags_and_falls():
    n = d03_numbers()
    ys = n["descent"][:, 1]
    assert torch.all(ys[1:] * ys[:-1] < 0)  # y changes sign at every step
    values = n["descent_values"]
    assert torch.all(values[1:] < values[:-1])
    assert torch.allclose(values, f(n["descent"]))


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = GradientFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "There ∇f = (2, 3), and it meets the contour at a right angle." in words
    assert any("|∇f| = 3.61" in w for w in words)
    assert "No. It misses by 35.8°." in words
    assert any("x.grad becomes (4, 6)" in w for w in words)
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
            GradientFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
