import math

import numpy as np
import pytest
from d01_derivative import X0, DerivativeFilm, d01_numbers
from manim import tempconfig
from PIL import Image


def test_secant_tends_to_the_derivative():
    n = d01_numbers()
    assert n["exact"] == pytest.approx(math.cos(X0))
    assert n["autograd_error"] == 0.0
    assert abs(n["first_central"] - n["exact"]) < abs(n["first_slope"] - n["exact"])


def test_forward_is_first_order_and_central_second():
    n = d01_numbers()
    assert n["fwd_slope"] == pytest.approx(1.0, abs=0.02)
    assert n["cen_slope"] == pytest.approx(2.0, abs=0.02)
    (_, f1, c1), (_, f2, c2), (_, f3, c3) = n["table"]
    assert 8 < f1 / f2 < 12 and 8 < f2 / f3 < 12
    assert 80 < c2 / c3 < 120 and c1 > c2


def test_error_is_v_shaped():
    n = d01_numbers()
    h_best, e_best = n["best_forward"]
    assert 1e-10 < h_best < 1e-6
    assert n["fwd_err"][-1] > 100 * e_best  # h = 1e-16 is far worse than the best h
    assert n["tiny_h"] == 0.0
    assert n["float32_central"] > 1e-7
    assert n["gradcheck"]


def test_torch_gradient_edges():
    n = d01_numbers()
    assert min(n["edge_errors"]) > 5 * n["inside_error"]
    assert max(n["edge_errors_2"]) < min(n["edge_errors"])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = DerivativeFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any("Its slope is 0.0678." in w for w in words)
    assert any("cos 1 = 0.54." in w for w in words)
    assert any("13 values of sin x, 0.25 apart" in w for w in words)
    assert "So smaller h is not always better." in words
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
            DerivativeFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
