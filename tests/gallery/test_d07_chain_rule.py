import math

import numpy as np
import pytest
from d07_chain_rule import X0, ChainRuleFilm, d07_numbers
from manim import tempconfig
from PIL import Image


def test_scalar_chain():
    n = d07_numbers()
    expected = math.exp(math.sin(X0**2)) * math.cos(X0**2) * 2 * X0
    assert n["product"] == pytest.approx(expected, rel=1e-6)
    assert n["autograd"] == pytest.approx(n["product"], rel=1e-6)


def test_jacobian_chain_and_costs():
    n = d07_numbers()
    assert n["shapes"] == [(1, 3), (3, 4), (4, 5)]
    assert n["whole_shape"] == (1, 5)
    assert n["chain_matches"] and n["same_answer"]
    assert (n["left_flops"], n["right_flops"]) == (64, 150)
    assert n["left_steps"] == (24, 40) and n["right_steps"] == (120, 30)
    assert n["wide_right"] / n["wide_left"] > 400


def test_paths_add():
    d = d07_numbers()["diamond"]
    assert d["via_square"] + d["via_sin"] == pytest.approx(d["grad"], rel=1e-6)
    assert d["grad"] == pytest.approx(2 * math.sin(1) + math.cos(1), rel=1e-6)


def test_layer_by_hand_and_vjp():
    n = d07_numbers()
    assert n["z"] == [-0.5, -0.5]
    assert n["layer_matches"] and n["vjp_matches"]
    assert n["by_hand"][1][0] == 0.0
    assert abs(n["by_hand"][0][1] - 2 * n["slope"][0]) < 1e-12


def test_cut_paths_and_residual():
    n = d07_numbers()
    d = n["diamond"]
    assert abs(n["cut_grad"] - d["via_square"]) < 1e-6
    assert n["cubed_grad"] == 12.0
    assert abs(n["plain_deep"] - 1e-10) < 1e-20
    assert abs(n["residual_deep"] - 1.1**10) < 1e-12


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ChainRuleFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Then that row times J1: 64 flops in all." in words
    assert "Both entries of A v are -0.5, and tanh's slope there is 0.7864." in words
    assert "Same answer, allclose True, but 150 flops against 64." in words
    assert "Starting from the output side costs about 500 times less." in words
    assert any("Across paths, add: 2.22" in w for w in words)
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
            ChainRuleFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
