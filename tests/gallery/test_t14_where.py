import math

import numpy as np
from manim import tempconfig
from PIL import Image
from t14_where import WhereFilm, t14_numbers


def test_where_and_clamp():
    n = t14_numbers()
    assert n["mask"] == [False, False, False, True, True]
    assert np.allclose(n["leaky"].tolist(), [-0.2, -0.1, 0.0, 1.0, 2.0])
    assert n["leaky_ok"] and n["relu_ok"]
    assert n["clamped"].tolist() == [-1.0, -1.0, 0.0, 1.0, 1.0]
    assert n["clamp_grad"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]


def test_where_runs_both_branches():
    n = t14_numbers()
    assert math.isnan(n["bad_grad"][0]) and n["bad_grad"][1] == 0.25
    assert n["safe_grad"] == [0.0, 0.25]


def test_comparing_floats():
    n = t14_numbers()
    assert not n["eq"] and n["isclose"]
    assert n["close_ab"] and not n["close_ba"]
    assert not n["mask_grad"]
    assert np.allclose(n["ppo"].tolist(), [0.8, 1.0, 1.2])


def test_masks_and_where_gradient():
    n = t14_numbers()
    assert n["inner"] == [False, True, True, True, False]
    assert n["inner_count"] == 3 and n["inner_fraction"] == 0.6
    assert n["any"] and not n["all"]
    assert "ambiguous" in n["ambiguous"]
    assert n["where_one"] == [3, 4]
    assert n["where_grad"].tolist() == [0.1, 0.1, 0.1, 1.0, 1.0]


def test_clamp_edges_and_attention():
    n = t14_numbers()
    assert n["per_element"].tolist() == [-1.0, -1.0, 0.0, 1.0, 1.0]
    assert n["rails_crossed"].tolist() == [-1.0] * 5
    good, bad = n["attn"]
    assert good[2] == 0.0 and abs(sum(good) - 1.0) < 1e-12
    assert all(math.isnan(v) for v in bad)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = WhereFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "But the gradient at x = -1 is nan." in words
    assert any(w.startswith("So x.grad is [0.1, 0.1, 0.1, 1, 1].") for w in words)
    assert any(w.startswith("where takes a where the mask is True") for w in words)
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
            WhereFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
