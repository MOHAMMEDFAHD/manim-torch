import math

import numpy as np
import pytest
from l08_determinant import SIZE, DeterminantFilm, l08_numbers
from manim import tempconfig
from PIL import Image


def test_three_ways_to_the_same_area():
    n = l08_numbers()
    assert n["det_a"] == 5.0
    assert n["ad_bc"] == n["det_a"]
    assert n["lu_det"] == pytest.approx(n["det_a"])
    assert n["eig_product"] == pytest.approx(n["det_a"], abs=1e-5)


def test_sign_product_and_flat():
    n = l08_numbers()
    assert n["det_flip"] == -1.0
    assert n["det_product"] == n["det_a"] * n["det_stretch"] == 10.0
    assert n["det_flat"] == 0.0
    assert math.copysign(1.0, n["det_flat"]) == 1.0  # shown as 0, not -0


def test_gradient_is_det_times_inverse_transpose():
    n = l08_numbers()
    assert n["grad_formula"]
    assert n["grad"].tolist() == [[3.0, -1.0], [-1.0, 2.0]]


def test_high_dimensions():
    n = l08_numbers()
    assert math.isinf(n["det_big"])
    assert n["det_small"] == 0.0
    assert n["slog_big"][0] == 1.0
    assert n["slog_big"][1] == pytest.approx(SIZE * math.log(2), rel=1e-6)
    assert n["slog_small"][1] == pytest.approx(-SIZE * math.log(2), rel=1e-6)
    assert n["cond_small"] == pytest.approx(1.0)
    assert n["logdet_a"] == pytest.approx(math.log(5))
    assert math.isnan(n["logdet_flip"])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = DeterminantFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Its area is 5. Every shape in the plane grows by that same factor." in words
    assert any("but det = -1" in w for w in words)
    assert any("5 = 10." in w and "area by 5" in w for w in words)
    assert any("det = 0." in w for w in words)
    assert any("500 · log 2 = 347" in w for w in words)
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
            DeterminantFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
