import math

import numpy as np
import torch
from d08_reverse_mode import ReverseModeFilm, W, X, d08_numbers
from manim import tempconfig
from PIL import Image


def test_gradients_are_autograds_and_match_the_maths():
    n = d08_numbers()
    x, w = torch.tensor(X, dtype=torch.float64), torch.tensor(W, dtype=torch.float64)
    assert n["x_grad"].item() == n["graph"].node(0).grad.item()
    assert n["w_grad"].item() == n["graph"].node(1).grad.item()
    assert math.isclose(n["x_grad"].item(), w * math.cos(x * w) + 1)
    assert math.isclose(n["w_grad"].item(), x * math.cos(x * w))


def test_local_steps_add_up_to_the_gradients():
    n = d08_numbers()
    assert n["add_to_sin"].item() == n["add_to_x"].item() == 1.0
    assert n["sin_to_mul"].item() == n["cos"].item()
    assert n["mul_to_x"].item() + n["add_to_x"].item() == n["x_grad"].item()
    assert n["mul_to_w"].item() == n["w_grad"].item()


def test_film_runs_and_says_what_pytorch_computed():
    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        film = ReverseModeFilm()
        film.render()
    words = " ".join(w for _, w in film.captions)
    assert film.poster is not None
    assert "sin(6) = -0.279" in words
    assert "cos(6) = 0.96" in words
    assert "1 + 2.88 = 3.88" in words
    assert "1.92 to w" in words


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
            ReverseModeFilm().render()
        frames.append(np.asarray(Image.open(next((tmp_path / str(run)).rglob("*.png")))))
    assert np.array_equal(frames[0], frames[1])
