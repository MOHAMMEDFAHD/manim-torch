import math

import numpy as np
from d14_integration import IntegrationFilm, d14_numbers
from manim import tempconfig
from PIL import Image


def test_trapezoids_and_the_error_ratio():
    n = d14_numbers()
    assert math.isclose(n["areas"][0], 1.8961189, abs_tol=1e-6)
    assert all(math.isclose(r, 4.0, abs_tol=0.05) for r in n["ratios"])
    assert math.isclose(n["code_area"], 1.99984, abs_tol=1e-5)


def test_running_integral_and_curvature():
    n = d14_numbers()
    assert np.allclose(n["running"], n["exact_running"], atol=2e-3)
    assert n["running"][-1] == n["areas"][3]
    assert n["sin_two"] < 2 and n["exp_two"] > n["exp_exact"]


def test_gradient_weights_and_auc():
    n = d14_numbers()
    h = math.pi / 4
    assert np.allclose(n["weights"], [h / 2, h, h, h, h / 2])
    assert math.isclose(n["auc"], n["rank_auc"], abs_tol=1e-6)


def test_by_hand_simpson_and_pitfalls():
    n = d14_numbers()
    assert math.isclose(n["by_hand"], n["areas"][0], rel_tol=1e-12)
    assert math.isclose(n["inner_sum"], 1 + math.sqrt(2), rel_tol=1e-12)
    assert abs(n["simpson"] - 2.0) < n["errors"][0] / 20
    assert math.isclose(n["no_x"], n["inner_sum"], rel_tol=1e-12)
    assert math.isclose(n["with_dx"], n["areas"][0], rel_tol=1e-12)
    assert n["uneven"] < n["areas"][0]
    assert all(
        math.isclose(a, k * n["areas"][0], rel_tol=1e-12)
        for k, a in enumerate(n["batch_areas"], start=1)
    )


def test_density_checks():
    n = d14_numbers()
    assert math.isclose(n["density_total"], 1.0, rel_tol=1e-5)
    assert math.isclose(n["density_var"], 1.0, rel_tol=1e-4)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = IntegrationFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Four trapezoids give 1.89612. The gaps under the curve are the error." in words
    assert "Double to 8: the error drops from 0.104 to 0.0258." in words
    assert "In code: 101 points give 1.99984, against the exact 2." in words
    assert "0.7854 times 2.4142 is 1.89612, as before." in words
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
            IntegrationFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
