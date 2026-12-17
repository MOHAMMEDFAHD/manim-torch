import numpy as np
from l16_pinv import PinvFilm, l16_numbers
from manim import tempconfig
from PIL import Image


def test_the_best_line_beats_the_guesses():
    n = l16_numbers()
    assert n["best_sse"] < min(n["guess_sse"])
    assert np.allclose(n["fit"], [0.9943, 1.4505], atol=1e-4)


def test_the_residual_is_perpendicular():
    n = l16_numbers()
    assert np.allclose(n["x3"], [1.5, 0.5])
    assert np.allclose(n["proj"], [1.5, 2.0, 2.5])
    assert n["at_r"] == [0.0, 0.0]
    assert np.allclose(n["normal_x"], n["x3"])


def test_normal_equations_lose_accuracy():
    n = l16_numbers()
    assert np.isclose(n["cond_normal"], n["cond"] ** 2, rtol=0.05)
    assert n["err_normal"] > 1e4 * n["err_lstsq"]


def test_pinv_shortest_answer_and_tiny_sigma():
    n = l16_numbers()
    assert n["rep_sigma"][1] == 0.0
    assert np.allclose(n["rep_pinv"], [1.0, 1.0])
    assert abs(n["nudged_pinv"][0]) > 1000
    assert np.allclose(n["nudged_rtol"], [1.0, 1.0])


def test_gradient_descent_reaches_lstsq():
    gap = l16_numbers()["gd_gap"]
    assert gap[10] > gap[50] > gap[300] and gap[300] < 1e-4


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = PinvFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "x* = (1.5, 0.5): intercept 1.5, slope 0.5." in words
    assert any(w.startswith("torch.linalg.lstsq finds the best line") for w in words)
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
            PinvFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
