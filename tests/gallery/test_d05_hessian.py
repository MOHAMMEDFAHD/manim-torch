import numpy as np
import pytest
import torch
from d05_hessian import HessianFilm, d05_numbers, verdict
from manim import tempconfig
from PIL import Image


def test_gallery_verdicts():
    g = d05_numbers()["gallery"]
    assert g["bowl"]["eig"].tolist() == [2.0, 4.0] and g["bowl"]["verdict"] == "minimum"
    assert g["dome"]["verdict"] == "maximum"
    assert g["saddle"]["eig"].tolist() == [-2.0, 2.0] and g["saddle"]["verdict"] == "saddle"
    for name in g:
        assert g[name]["grad"].tolist() == [0.0, 0.0]


def test_twisted_saddle_axes():
    n = d05_numbers()
    assert n["twist_h"].tolist() == [[0.0, 2.0], [2.0, 0.0]]
    assert n["twist_eig"].tolist() == [-2.0, 2.0]
    up = n["twist_vec"][:, 1]
    assert torch.allclose(up.abs(), torch.full((2,), 2**-0.5))
    assert n["symmetric"] and n["fwd_rev"]


def test_quadratic_model_error_is_cubic():
    errors = d05_numbers()["errors"]
    ratio = errors[1.0] / errors[0.1]
    assert 500 < ratio < 2000


def test_zero_eigenvalue_and_valley():
    n = d05_numbers()
    assert torch.equal(n["flat_h"]["y4"], n["flat_h"]["y3"])
    assert n["flat_verdict"] == "can't tell"
    assert verdict(torch.tensor([1.0, 2.0])) == "minimum"
    assert n["valley_ratio"] == 25.0
    walk = n["walk"]
    assert walk[-1, 0] > 0.2  # x is still far from 0 after 30 steps
    assert torch.all(walk[1:, 1] * walk[:-1, 1] < 0)  # y bounces
    assert n["size_bytes"] == pytest.approx(4e12)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = HessianFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any("A saddle. ∇f = (0, 0) here too" in w for w in words)
    assert any("bends up, with curvature 2." in w for w in words)
    assert any("That ratio, 25, is the condition number" in w for w in words)
    assert any("still at x = 0.227" in w for w in words)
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
            HessianFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
