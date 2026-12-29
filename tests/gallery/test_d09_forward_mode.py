import math

import numpy as np
import pytest
import torch
from d09_forward_mode import ForwardModeFilm, X, d09_numbers
from manim import tempconfig
from PIL import Image


def test_dual_passes_give_the_columns_of_j():
    n = d09_numbers()
    p1, p2 = n["pass1"], n["pass2"]
    assert p1["mul"] == (2.0, 2.0)
    assert p1["sin"][1] == pytest.approx(math.cos(X[0]))
    assert torch.allclose(torch.tensor([p1["mul"][1], p1["sin"][1]]), n["jac"][:, 0])
    assert torch.allclose(torch.tensor([p2["mul"][1], p2["sin"][1]]), n["jac"][:, 1])
    assert n["jac_rev_same"]
    assert torch.equal(n["jvp_e1"], n["jac"][:, 0])


def test_forward_mode_is_exact_and_shapes_must_match():
    n = d09_numbers()
    assert n["finite_error"] > 1e-5  # the finite difference misses
    assert "different size" in n["wrong"]
    assert n["wave_shape"] == (1000,) and n["wave_same"]


def test_by_hand_any_direction_and_steps():
    n = d09_numbers()
    assert n["hand"] == {"sq": (4.0, 4.0), "lin": (6.0, 3.0), "out": (10.0, 7.0)}
    assert torch.allclose(n["jvp_diag"], n["jac"][:, 0] + n["jac"][:, 1])
    fds = [fd for _, fd in n["steps"]]
    assert abs(fds[1] - 2.0) < abs(fds[2] - 2.0)
    assert abs(fds[2] - 2.0) > 0.1


def test_temperature():
    n = d09_numbers()
    assert n["dprobs_same"]
    assert n["dprobs"][0] < 0 < n["dprobs"][1]
    assert abs(sum(n["dprobs"])) < 1e-12


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ForwardModeFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "The product: value 2, tangent 1·2 + 1·0 = 2." in words
    assert "Add: 10 + 7ε. The value is f(2), and the ε part is 7." in words
    assert "sin: value 0.841, tangent cos(1)·1 = 0.54." in words
    assert any("off by 3.32e-04" in w for w in words)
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
            ForwardModeFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
