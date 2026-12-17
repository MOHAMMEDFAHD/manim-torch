import math
from itertools import pairwise

import numpy as np
from l14_power_iteration import PowerIterationFilm, l14_numbers
from manim import tempconfig
from PIL import Image


def test_the_arrow_locks_on_and_the_error_falls_by_a_third():
    n = l14_numbers()
    assert np.allclose(n["top"], [1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert math.isclose(n["rayleigh"][-1], 3.0)
    errors = n["errors"][6:14]  # small angles, where angle and tan agree
    ratios = [b / a for a, b in pairwise(errors)]
    assert np.allclose(ratios, 1 / 3, rtol=1e-3)
    assert n["steps"] == 15


def test_a_close_gap_is_slow():
    n = l14_numbers()
    assert math.isclose(n["close_ratio"], 1.95 / 2.05)
    assert n["close_steps"] > 20 * n["steps"]


def test_largest_in_size_and_edge_cases():
    n = l14_numbers()
    assert math.isclose(n["neg_rayleigh"][-1], -4.0, abs_tol=1e-6)
    signs = [np.sign(v[1]) for v in n["neg_path"]]
    assert all(a != b for a, b in pairwise(signs))
    assert n["swap_path"][0] == n["swap_path"][2] != n["swap_path"][1]
    assert np.allclose(n["stuck"], [1 / math.sqrt(2), -1 / math.sqrt(2)])


def test_spectral_norm_catches_up():
    n = l14_numbers()
    est = n["sn_estimates"]
    assert abs(est[-1] - n["sn_true"]) < abs(est[0] - n["sn_true"])
    assert math.isclose(est[-1], n["sn_true"], rel_tol=1e-3)
    assert math.isclose(n["sn_normalised"], 1.0, rel_tol=1e-3)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = PowerIterationFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "So 15 steps reach an error of one in a million." in words
    assert "The line is almost flat. The same accuracy takes 316 steps." in words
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
            PowerIterationFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
