import numpy as np
import torch
from l12_qr import QRFilm, gram_schmidt, l12_numbers
from manim import tempconfig
from PIL import Image


def test_gram_schmidt_gives_q_and_r():
    n = l12_numbers()
    assert n["orthonormal"] and n["rebuilds"]
    assert torch.equal(n["r"], torch.triu(n["r"]))
    assert (torch.diag(n["r"]) > 0).all()


def test_torch_differs_only_in_signs():
    n = l12_numbers()
    assert n["same_up_to_signs"]
    assert n["signs"] == [-1.0, -1.0, 1.0]
    assert n["rebuilt_q"]


def test_the_mirror_sends_a1_to_the_axis():
    n = l12_numbers()
    a1 = n["a"][:, 0]
    assert np.allclose(n["reflected"], [-a1.norm().item(), 0.0, 0.0])
    assert n["mirror_is_orthogonal"]


def test_householder_stays_orthogonal_where_gram_schmidt_does_not():
    n = l12_numbers()
    assert n["loss_gs"] > 0.5
    assert n["loss_hh"] < 1e-12
    assert n["modes"]["complete"] == [(5, 5), (5, 3)]
    assert n["orthogonal_init"]


def test_gram_schmidt_on_a_random_matrix():
    a = torch.randn(6, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    q, r = gram_schmidt(a)
    assert torch.allclose(q @ r, a)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = QRFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Step 1: q1 is a1 shrunk to length 1. a1 is 2.24 long." in words
    assert "Step 3: a3 has two shadows, 1.79 on q1 and 0.683 on q2." in words
    assert any("(-2.24, 0, 0)" in w for w in words)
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
            QRFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
