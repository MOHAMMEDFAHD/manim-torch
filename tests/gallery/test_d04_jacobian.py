import math

import numpy as np
import pytest
import torch
from d04_jacobian import POINT, JacobianFilm, cell, d04_numbers
from manim import tempconfig
from PIL import Image


def test_jacobian_of_the_polar_map():
    n = d04_numbers()
    r, th = POINT
    expected = torch.tensor([[math.cos(th), -r * math.sin(th)], [math.sin(th), r * math.cos(th)]])
    assert torch.allclose(n["j"], expected)
    assert n["same"]
    assert n["det"] == pytest.approx(r)


def test_the_cell_straightens_and_its_area_tends_to_det():
    n = d04_numbers()
    start, end = n["start"], n["end"]
    assert end["gap"] < start["gap"] / 20
    assert end["area_ratio"] == pytest.approx(n["det"], abs=0.02)
    # gap / h shrinks in proportion to h
    assert cell(0.1)["gap"] == pytest.approx(10 * cell(0.01)["gap"], rel=0.05)


def test_centre_and_shape():
    n = d04_numbers()
    assert n["j0"][:, 1].tolist() == [0.0, 0.0]
    assert n["det0"] == 0.0
    assert n["wide_shape"] == (2, 3)
    assert n["wide"].tolist() == [[2.0, 1.0, 0.0], [0.0, 1.0, 1.0]]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = JacobianFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any("(0.707, 0.707), is where a step in r goes" in w for w in words)
    assert any("Here it is 2, the radius r" in w for w in words)
    assert any("so its Jacobian is 2 by 3" in w for w in words)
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
            JacobianFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
