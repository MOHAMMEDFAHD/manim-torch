import math

import numpy as np
import pytest
import torch
from l06_vector_norms import INF, STAR, VectorNormsFilm, X, ball, l06_numbers
from manim import tempconfig
from PIL import Image


def test_the_readings_of_x():
    n = l06_numbers()
    assert n["readings"] == {1.0: 7.0, 2.0: 5.0, INF: 4.0, 0.0: 2.0}
    r = n["readings"]
    assert r[INF] <= r[2.0] <= r[1.0]
    assert n["unit"].tolist() == pytest.approx([0.6, -0.8])
    assert n["unit_size"] == pytest.approx(1.0)


def test_norms_rank_two_vectors_differently():
    n = l06_numbers()
    r, o = n["readings"], n["other"]
    assert r[1.0] > o[1.0]
    assert r[2.0] == o[2.0]
    assert r[INF] < o[INF]


@pytest.mark.parametrize("p", [1.0, 2.0, INF, STAR])
def test_every_ball_point_has_norm_one(p):
    points = ball(p)
    sizes = torch.linalg.vector_norm(points, ord=p, dim=1)
    assert torch.allclose(sizes, torch.ones_like(sizes), atol=1e-5)


def test_below_one_is_not_a_norm():
    n = l06_numbers()
    assert n["star_sum"] == pytest.approx(4.0)
    assert n["star_parts"] == pytest.approx(2.0)
    assert n["star_sum"] > n["star_parts"]
    assert n["midpoint"] > 1  # the chord leaves the ball: not convex
    for whole, parts in n["triangle"].values():
        assert whole <= parts + 1e-6


def test_l1_touches_the_line_on_an_axis():
    n = l06_numbers()
    assert n["l1_point"].tolist() == pytest.approx([0.0, 1.0], abs=1e-4)
    assert n["l2_point"].tolist() == pytest.approx([0.4, 0.8], abs=1e-4)
    assert n["l2_size"] == pytest.approx(2 / math.sqrt(5), abs=1e-6)


def test_gradients():
    n = l06_numbers()
    g = n["grads"]
    x = torch.tensor(X)
    assert torch.allclose(g[2.0], x / x.norm())
    assert torch.equal(g[1.0], torch.sign(x))
    assert g[INF].tolist() == [0.0, -1.0]
    assert n["zero_grad"].tolist() == [0.0, 0.0]
    assert n["zero_normalize"].tolist() == [0.0, 0.0]
    assert all(math.isnan(v) for v in n["zero_by_hand"])
    assert n["row_norms"].tolist() == [5.0, 10.0]
    assert n["row_units"].tolist() == pytest.approx([1.0, 1.0])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = VectorNormsFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any("|3| + |-4| = 7" in w for w in words)
    assert any("max(|x_i|) = 4" in w for w in words)
    assert any("touches with a corner, at (0, 1)" in w for w in words)
    assert any("shorter, 2, than going straight, 4" in w for w in words)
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
            VectorNormsFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
