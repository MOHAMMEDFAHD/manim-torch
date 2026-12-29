import math

import numpy as np
import pytest
from d06_graph import GraphFilm, W, X, d06_numbers
from manim import tempconfig
from PIL import Image


def test_values_and_names():
    n = d06_numbers()
    v = n["values"]
    assert v["a"] == X * W
    assert v["y"] == pytest.approx(math.sin(X * W) + X)
    assert n["names"] == {
        "x": "AccumulateGrad",
        "w": "AccumulateGrad",
        "a": "MulBackward0",
        "b": "SinBackward0",
        "y": "AddBackward0",
    }
    assert n["links"]["y"] == ["SinBackward0", "AccumulateGrad"]
    assert n["same_leaf_node"]
    assert n["leaves"] == {"x": True, "a": False, "x_grad_fn": True}


def test_x_gets_the_sum_of_both_paths():
    n = d06_numbers()
    g = n["grads"]
    assert g["x"] == pytest.approx(W * math.cos(X * W) + 1)
    assert g["w"] == pytest.approx(X * math.cos(X * W))
    assert g["b"] == 1.0  # read before the failed second backward
    assert n["via_mul"] + n["via_add"] == pytest.approx(g["x"])


def test_freed_and_not_recorded():
    n = d06_numbers()
    assert n["again"].startswith("Trying to backward through the graph a second time")
    assert n["no_grad"] == (True, False)
    assert n["detached"]
    assert n["branch"] == {1.0: "MulBackward0", -1.0: "NegBackward0"}


def test_saved_values_inplace_and_accumulation():
    n = d06_numbers()
    assert n["saved"]["mul"] == (2.0, 3.0) and n["saved"]["sin"] == 6.0
    assert "modified by an inplace operation" in n["inplace"]
    assert n["non_leaf_none"]
    first, second = n["accum"]
    assert abs(second - 2 * first) < 1e-5


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = GraphFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Ask PyTorch what made y. It prints AddBackward0." in words
    assert "Its AccumulateGrad node adds them: x.grad = 3.88." in words
    assert "3.88 becomes 7.76. The new gradient is added, not stored." in words
    assert any("PyTorch checks this is True" in w for w in words)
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
            GraphFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
