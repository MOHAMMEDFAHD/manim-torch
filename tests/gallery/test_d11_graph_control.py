import numpy as np
from d11_graph_control import GraphControlFilm, d11_numbers
from manim import tempconfig
from PIL import Image


def test_backward_adds_and_zero_grad_empties():
    n = d11_numbers()
    assert n["levels"] == [2.0, 4.0, 6.0]
    assert n["emptied"] is None
    assert n["accumulation_same"]


def test_detach_cuts_the_edge_but_shares_memory():
    n = d11_numbers()
    assert n["detached_grad"] == 1.0 and n["whole_grad"] == 3.0
    assert n["same_memory"] and not n["y_requires_grad"]
    assert n["after_write"] == [100.0, 2.0, 3.0]


def test_leaves_and_recording():
    n = d11_numbers()
    assert n["leaf"] == (True, False)
    assert n["missing"] is None and n["retained"] == 12.0
    assert not n["quiet"] and n["loud"] and n["inference"]
    assert n["refused"].startswith("Inference tensors cannot be saved")


def test_scaling_by_hand_and_set_to_none():
    n = d11_numbers()
    assert n["hand_full"] == 15.0 and n["hand_steps"] == [2.5, 15.0]
    assert n["unscaled"] == 30.0
    assert n["kept_zero"] == 0.0


def test_int_refused_and_freezing():
    n = d11_numbers()
    assert n["int_refused"].startswith(
        "Only Tensors of floating point and complex dtype can require gradients"
    )
    assert n["frozen_none"] and n["trained_grad"]
    assert n["trainable"] == 4 and n["total"] == 19


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = GraphControlFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Call it again. The new 2 is added, not swapped in: 4." in words
    assert "In two halves, each divided by 2, the bucket fills to 2.5, then 15." in words
    assert "Only the direct path counts: w.grad = w · w = 1, not the 3 of w³." in words
    assert "After backward, b.grad is None. Call b.retain_grad() first if you want it." in words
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
            GraphControlFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
