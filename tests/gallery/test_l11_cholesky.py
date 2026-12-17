import math

import numpy as np
from l11_cholesky import CholeskyFilm, l11_numbers
from manim import tempconfig
from PIL import Image


def test_l_by_hand_and_as_a_map():
    n = l11_numbers()
    assert n["llt_ok"]
    assert np.allclose(n["l"].tolist(), [[2.0, 0.0], [1.0, math.sqrt(2)]])
    assert np.allclose((n["shear"] @ n["diag"]).tolist(), n["l"].tolist())
    assert np.allclose(n["x_cov"].tolist(), n["a"].tolist(), atol=0.25)


def test_positive_entries_are_not_enough():
    n = l11_numbers()
    assert n["bad_under_root"] == -3.0
    assert n["bad_info"] == 2 and n["bad_quad"] < 0
    assert n["bad_eigvals"][0] < 0
    assert "not positive-definite" in n["bad_error"]
    assert n["semi_info"] == 2 and n["jittered"][1, 1] > 0


def test_solve_logdet_and_distributions():
    n = l11_numbers()
    assert n["solve_ok"] and np.allclose(n["solve"], [1.0, 1.0])
    assert math.isclose(n["logdet_l"], n["logdet"])
    assert n["mvn_ok"]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = CholeskyFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any(w.startswith("Top left: a11") and w.endswith("square root, 2.") for w in words)
    assert "Then the square root of -3. There is no real L." in words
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
            CholeskyFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
