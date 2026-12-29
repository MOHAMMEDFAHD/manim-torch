import numpy as np
import torch
from d12_gradcheck import GradcheckFilm, d12_numbers
from manim import tempconfig
from PIL import Image


def test_the_two_jacobians_agree():
    n = d12_numbers()
    assert (n["eps"], n["atol"], n["rtol"]) == (1e-6, 1e-5, 1e-3)
    assert torch.allclose(n["analytic"], n["numeric"])
    assert n["gap"] < 1e-8 and n["passes"] and n["second"]
    assert not any(map(any, n["fails"]))


def test_the_elementwise_bug_fails_only_off_the_diagonal():
    n = d12_numbers()
    assert torch.equal(n["buggy"].diag(), n["analytic"].diag())
    assert n["bug_fails"] == [[i != j for j in range(3)] for i in range(3)]
    assert n["bug_message"].startswith("Jacobian mismatch")


def test_float32_fails_a_correct_backward():
    n = d12_numbers()
    assert not n["passes32"] and n["gap32"] > 1e-3
    assert all(map(all, n["fails32"]))


def test_cells_by_hand_and_mistakes():
    n = d12_numbers()
    assert torch.allclose(n["hand"], n["analytic"])
    assert torch.allclose(n["hand"].sum(1), torch.zeros(3, dtype=torch.float64))
    assert "incorrect number of gradients (expected 1, got 2)" in n["too_many"]
    assert n["no_input"].startswith("gradcheck expects at least one input tensor")


def test_straight_through():
    n = d12_numbers()
    assert n["ste_out"] == [0.0, 2.0]
    assert n["round_grad"] == [0.0, 0.0] and n["ste_grad"] == [1.0, 1.0]
    assert n["ste_check"] is False


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = GradcheckFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "The largest gap is 4.84e-11, far inside the tolerance. All nine cells pass." in words
    assert any(w.startswith("6 of 9 cells fail") for w in words)
    assert "Every cell fails. The largest gap is 0.0285." in words
    assert any(w.startswith("Off it: minus y₀ y₁, -0.145.") for w in words)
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
            GradcheckFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
