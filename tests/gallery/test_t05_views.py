import textwrap

import numpy as np
import pytest
import torch
from manim import tempconfig
from PIL import Image
from t05_views import PERMUTATION, WRITE_AT, WRITE_VALUE, ViewsFilm, addresses, t05_numbers


def test_addresses_match_the_stride_formula():
    # addresses() measures with data_ptr; the stride formula must agree.
    for t in (torch.arange(6).reshape(2, 3), torch.arange(6).reshape(2, 3).T):
        for index, address in addresses(t).items():
            formula = t.storage_offset() + sum(
                i * s for i, s in zip(index, t.stride(), strict=True)
            )
            assert address == formula


def test_transpose_moves_no_data():
    n = t05_numbers()
    assert n["a_stride"] == (3, 1) and n["b_stride"] == (1, 3)
    assert n["b_shape"] == n["a_shape"][::-1]
    assert n["same_memory"]
    assert (n["a_contiguous"], n["b_contiguous"]) == (True, False)
    # Row order of B visits memory out of order.
    assert n["walk"] == [0, 3, 1, 4, 2, 5]


def test_a_write_through_one_view_shows_in_the_other():
    n = t05_numbers()
    assert n["b2"][WRITE_AT].item() == WRITE_VALUE
    assert n["a2"][n["a2_index"]].item() == WRITE_VALUE
    assert n["a2_index"] == WRITE_AT[::-1]
    assert n["a"][n["a2_index"]].item() != WRITE_VALUE  # the film's A was not touched


def test_view_contiguous_and_reshape():
    n = t05_numbers()
    with pytest.raises(RuntimeError) as error:
        n["b"].view(6)
    assert str(error.value) == n["refusal"]
    # The film wraps the message over lines; the words must stay PyTorch's.
    message = "RuntimeError: " + n["refusal"]
    assert " ".join(textwrap.wrap(message, 40)) == message
    assert n["c_new_memory"] and n["c_contiguous"] and n["c_stride"] == (2, 1)
    assert n["flat"].tolist() == n["walk"] == n["copy_values"]
    assert n["copy_new_memory"] and n["r_same_memory"]
    assert not n["r_equals_t"]


def test_permute_moves_shape_and_strides_together():
    n = t05_numbers()
    assert n["p_shape"] == tuple(n["x_shape"][k] for k in PERMUTATION)
    assert n["p_stride"] == tuple(n["x_stride"][k] for k in PERMUTATION)
    assert n["p_same_memory"]
    assert n["chw_shape"] == (8, 3, 32, 32)
    assert n["chw_stride"] == tuple(n["images_stride"][k] for k in (0, 3, 1, 2))
    assert not n["chw_contiguous"]
    sizes = n["chw_shape"]
    assert n["chw_fixed_stride"] == tuple(int(np.prod(sizes[k + 1 :])) for k in range(len(sizes)))


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ViewsFilm()
        film.render()
    words = [w for _, w in film.captions]
    n = t05_numbers()
    assert film.poster is not None
    assert any(f"{n['a_stride']} became {n['b_stride']}" in w for w in words)
    assert any(f"memory cell {n['written_address']}" in w for w in words)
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
            ViewsFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
