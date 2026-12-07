import numpy as np
import pytest
import torch
from manim import tempconfig
from PIL import Image
from t08_broadcasting import (
    A_SHAPE,
    B_SHAPE,
    COL,
    PRED,
    ROW,
    TARGET,
    BroadcastingFilm,
    _floats,
    t08_numbers,
)

from manim_torch.core.broadcast import broadcast_plan


def test_shapes_come_from_pytorch():
    n = t08_numbers()
    assert n["plan"].result == n["shape_result"] == tuple(torch.broadcast_shapes(A_SHAPE, B_SHAPE))
    assert n["plan"].operands[1].padded == (1, 5, 1)


def test_stretch_is_stride_zero_and_sums_are_right():
    n = t08_numbers()
    assert n["b_expanded"].stride() == (0, 1)
    assert torch.equal(n["out"], n["m"] + n["b"])
    # The gradient of b is the gradient of the result summed over the stretched rows.
    assert torch.equal(n["b_grad"], n["grad_out"].sum(dim=0))


def test_the_refused_case_really_fails():
    n = t08_numbers()
    assert "must match" in n["error"]
    with pytest.raises(ValueError, match="cannot broadcast"):
        broadcast_plan((3,), (4,))


def test_expand_shares_memory_and_repeat_copies():
    n = t08_numbers()
    assert n["e_stride"] == (0, 1) and n["e_same_memory"]
    assert n["r_stride"] == (3, 1) and not n["r_same_memory"] and n["r_numel"] == 12
    assert "single memory location" in n["write_error"]
    assert "doesn't match the broadcast shape" in n["inplace_error"]


def test_both_sides_stretch_into_a_table():
    n = t08_numbers()
    assert n["table_shape"] == (len(COL), len(ROW))
    assert n["table"].tolist() == [[c * r for r in ROW] for c in COL]
    assert n["col_wide"].stride() == (1, 0) and n["row_tall"].stride() == (0, 1)


def test_the_loss_bug():
    n = t08_numbers()
    assert n["diff_shape"] == (3, 3)
    right = sum((p - t) ** 2 for p, t in zip(PRED, TARGET, strict=True)) / len(PRED)
    assert n["right_loss"] == pytest.approx(right)
    assert n["wrong_loss"] == pytest.approx(n["library_loss"])
    assert n["wrong_loss"] > n["right_loss"]
    assert "broadcasting" in n["loss_warning"]
    # The code on screen writes floats, as the tensors are.
    assert _floats(PRED) == "[2., 3., 5.]"
    assert torch.equal(eval(f"torch.tensor({_floats(PRED)})"), n["pred"])


def test_film_runs_and_says_what_pytorch_computed():
    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        film = BroadcastingFilm()
        film.render()
    words = " ".join(w for _, w in film.captions)
    assert film.poster is not None
    n = t08_numbers()
    assert f"The result has shape {n['plan'].result}" in words
    assert "b.grad is (4, 3, 4)" in words
    assert "The loss comes out 2.33 instead of 0.333" in words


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
            BroadcastingFilm().render()
        frames.append(np.asarray(Image.open(next((tmp_path / str(run)).rglob("*.png")))))
    assert np.array_equal(frames[0], frames[1])
