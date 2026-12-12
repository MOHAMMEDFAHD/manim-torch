import math

import numpy as np
import torch
from l15_svd import SVDFilm, l15_numbers, rotations
from manim import tempconfig
from PIL import Image


def test_turn_stretch_turn():
    n = l15_numbers()
    assert n["rebuilds_a"]
    assert torch.det(n["u"]) > 0 and torch.det(n["v"]) > 0
    assert math.isclose(n["u_angle"], 22.5, abs_tol=1e-9)
    assert n["s"][0] > n["s"][1] > 0


def test_rotations_keep_the_product():
    a = torch.tensor([[1.0, 2.0], [-1.0, 3.0]], dtype=torch.float64)
    u, s, v = rotations(a)
    assert torch.allclose(u @ torch.diag(s) @ v.T, a)
    assert torch.det(u) > 0 and torch.det(v) > 0


def test_eckart_young_on_the_picture():
    n = l15_numbers()
    for k, info in n["rebuilds"].items():
        if k < n["picture_rank"]:
            assert math.isclose(info["spectral"], info["next"], rel_tol=1e-9)
    assert n["picture_rank"] == 23
    assert n["rebuilds"][23]["relative"] < 1e-12


def test_rank_needs_a_threshold():
    n = l15_numbers()
    assert n["low_rank"] == 2
    assert (n["noisy_rank"], n["noisy_rank_atol"]) == (4, 2)
    assert n["nan_grad"]
    assert n["svdvals_grad"] == [1.0, 1.0, 1.0]
    assert n["lowrank_error"] < 1e-4


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = SVDFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "It lands exactly on the ellipse A made. U Σ Vᵀ equals A: True." in words
    assert "The error, in the spectral norm, is 9.64." in words
    assert "Here that gives 23." in words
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
            SVDFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
