import math

import numpy as np
from l17_matrix_exp import MatrixExpFilm, l17_numbers
from manim import tempconfig
from PIL import Image


def test_a_turn_generator_gives_a_rotation():
    n = l17_numbers()
    c = math.sqrt(0.5)
    assert np.allclose(n["rot"].tolist(), [[c, -c], [c, c]])
    assert n["rot_orth"] and math.isclose(n["rot_det"], 1.0)
    assert not np.allclose(n["entrywise"].tolist(), n["rot"].tolist())


def test_spiral_and_shear():
    n = l17_numbers()
    assert all(math.isclose(e.real, -0.25) for e in n["spiral_eig"])
    assert np.hypot(*n["spiral_end"]) < 2.0
    assert n["shear_sq"] == [[0.0, 0.0], [0.0, 0.0]]
    assert n["shear_exp"].tolist() == [[1.0, 0.75], [0.0, 1.0]]


def test_rules_series_and_powers():
    n = l17_numbers()
    assert not n["commute"]
    assert not np.allclose(n["sum_exp"].tolist(), n["exp_prod"].tolist())
    assert math.isclose(n["det_exp"], n["exp_tr"])
    assert n["series_err"][9] < 1e-8 < n["series_err"][0]
    assert n["far_series"] > 2 * n["far_exp"]
    assert math.isclose(n["far_exp"], math.exp(-20), rel_tol=1e-9)
    assert n["fib_power"].tolist() == [[89, 55], [55, 34]]
    assert n["fib_inverse"].tolist() == [[0.0, 1.0], [1.0, -1.0]]
    assert n["orth_err"] < 1e-5


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = MatrixExpFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "F^10 holds the Fibonacci numbers 34, 55 and 89." in words
    assert any(w.startswith("Eigenvalues -0.25") for w in words)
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
            MatrixExpFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
