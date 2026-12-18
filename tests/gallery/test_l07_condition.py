import math

import numpy as np
from l07_condition import ConditionFilm, l07_numbers
from manim import tempconfig
from PIL import Image


def test_norms_come_from_the_singular_values():
    n = l07_numbers()
    smax, smin = n["s"]
    norms = n["norms"]
    assert math.isclose(norms["2"], smax) and math.isclose(norms["-2"], smin)
    assert math.isclose(norms["fro"], math.hypot(smax, smin))
    assert math.isclose(norms["fro"], norms["entries"])
    assert math.isclose(norms["nuc"], smax + smin)
    assert (norms["1"], norms["inf"]) == (2.1, 2.8)


def test_the_default_is_frobenius():
    n = l07_numbers()
    assert n["norms"]["default"] == n["norms"]["fro"]
    assert (n["eye_default"], n["eye_two"]) == (10.0, 1.0)


def test_the_worst_error_grows_by_kappa():
    n = l07_numbers()
    assert math.isclose(n["growth"], n["cond"], rel_tol=1e-9)
    assert math.isclose(n["cond"], n["s"][0] / n["s"][1])


def test_near_singular_and_singular():
    n = l07_numbers()
    conds = [row["cond"] for row in n["family"]]
    assert conds == sorted(conds)
    assert conds[-1] > 1000
    # inf or about 1e16: which one depends on the CPU's rounding.
    assert n["singular_cond"] > 1e15
    assert math.isclose(n["spectral_after"], 1.0, abs_tol=1e-5)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ConditionFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any(
        w.startswith("The 2-norm of a matrix is exactly that largest stretch") for w in words
    )
    assert "That is 2.23 here, not 2.19." in words
    assert "That is 4.98 times bigger: exactly κ." in words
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
            ConditionFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
