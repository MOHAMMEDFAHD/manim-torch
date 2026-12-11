import numpy as np
from d13_hessian_vector import HessianVectorFilm, d13_numbers
from manim import tempconfig
from PIL import Image


def test_derivatives_of_x_cubed():
    n = d13_numbers()
    assert n["values"] == [8.0, 12.0, 12.0, 6.0]
    assert not n["plain_requires_grad"]
    assert "does not require grad" in n["refused"]


def test_hessian_vector_product_three_ways():
    n = d13_numbers()
    assert n["hessian"] == [[2.0, 2.0], [2.0, 6.0]]
    assert n["hv"] == n["hv_reverse"] == n["hv_functional"] == [2.0, 2.0]
    assert np.allclose(n["quotients"][-1], n["hv"], atol=0.02)
    assert n["matches"]


def test_memory_and_penalty():
    n = d13_numbers()
    assert n["table"][-1] == (10**9, "4 EB", "4 GB")
    assert n["penalty"] > 0 and n["critic_grad"] > 0


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = HessianVectorFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "A second backward runs through those orange nodes: f″ = 6x = 12." in words
    assert any(w.startswith("The limit is Hv = (2, 2)") for w in words)
    assert "For a billion parameters the Hessian needs 4 EB." in words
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
            HessianVectorFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
