import numpy as np
import torch
from d10_backprop_mlp import CODE, CODE_STEPS, BackpropFilm, d10_numbers
from manim import tempconfig
from PIL import Image


def test_numbers_come_from_pytorch_and_match_the_formulas():
    n = d10_numbers()
    t = n["trace"]
    l1, l2 = t.layers
    assert n["check"] is True
    assert abs(n["loss_backward"] - t.loss) < 1e-6
    assert torch.allclose(l2.delta, t.probs - torch.eye(3, dtype=torch.float64)[n["y"]])
    i, j = n["edge2"]
    assert l2.weight_grad[i, j].abs() == l2.weight_grad.abs().max()
    assert torch.isclose(l2.weight_grad[i, j], l2.delta[i] * l1.a[j])
    i, j = n["edge1"]
    assert torch.isclose(l1.weight_grad[i, j], l1.delta[i] * t.x[j])


def test_the_code_on_screen_builds_the_same_network():
    from manim_torch.core.format import fmt
    from manim_torch.core.snippet import run_snippet

    n = d10_numbers()
    run = run_snippet(CODE)
    assert len(CODE_STEPS) == len(run.lines)
    assert run.stdout.splitlines() == ["True", fmt(n["trace"].loss)]
    w1 = run.namespace["l1"].weight.detach().double()
    assert torch.equal(w1, n["trace"].layers[0].weight)


def test_the_step_helps():
    n = d10_numbers()
    y = n["y"]
    assert n["after"].loss < n["trace"].loss
    assert n["after"].probs[y] > n["trace"].probs[y]


def test_batch_saturation_and_depth():
    n = d10_numbers()
    b = n["batch"]
    assert b["d2_shape"] == (4, 3)
    assert b["w2_shape"] == (3, 5)
    assert b["w2"] and b["b2"] and b["w1"]
    small, large = n["slopes"]
    assert bool((large < small).all())
    assert float(large.max()) < 0.02
    depth = n["depth"]
    assert len(depth) == 10
    assert depth[-1] > 50 * depth[0]


def test_film_runs_and_says_what_pytorch_computed():
    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        film = BackpropFilm()
        film.render()
    words = " ".join(w for _, w in film.captions)
    assert film.poster is not None
    assert "x = (1.54, -0.293, -2.18)" in words
    assert "-log 0.415 = 0.879" in words
    assert "(-0.585) × (-0.943) = 0.551" in words  # noqa: RUF001
    assert "allclose prints True" in words
    assert "the loss is 0.879, the same as in the diagram" in words
    assert "from 0.879 to 0.224" in words
    assert "δ is divided by 4" in words
    assert "Make the input 10 times bigger" in words
    assert "The last layer gets 0.0158; the first gets 2.04e-04, about 78 times less" in words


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
            BackpropFilm().render()
        frames.append(np.asarray(Image.open(next((tmp_path / str(run)).rglob("*.png")))))
    assert np.array_equal(frames[0], frames[1])
