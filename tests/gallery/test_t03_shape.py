import math

import numpy as np
import pytest
import torch
from manim import tempconfig
from PIL import Image
from t03_shape import BAD_SHAPE, LAYER, RESHAPES, SHAPE, ShapeFilm, t03_numbers


def test_numbers_come_from_pytorch():
    n = t03_numbers()
    x = n["x"]
    assert n["shape"] == SHAPE == tuple(x.shape)
    assert n["ndim"] == len(SHAPE) == x.dim()
    # The film counts a row, a layer, then everything.
    assert n["counts"] == [4, 12, 24]
    assert n["numel"] == math.prod(SHAPE) == x.numel()
    assert (n["size1"], n["size_last"]) == (x.size(1), x.size(-1)) == (3, 4)


def test_every_reshape_keeps_the_numbers_in_order():
    n = t03_numbers()
    for shape, tensor in zip(RESHAPES, n["reshaped"], strict=True):
        assert tensor.numel() == n["numel"]
        assert torch.equal(tensor.flatten(), n["x"].flatten())
        assert all(a == b for a, b in zip(shape, tensor.shape, strict=True) if a != -1)
    assert n["inferred"] == n["numel"] // RESHAPES[-1][-1] == 4


def test_the_refusal_is_what_pytorch_says():
    n = t03_numbers()
    with pytest.raises(RuntimeError) as error:
        n["x"].reshape(*BAD_SHAPE)
    assert str(error.value) == n["refusal"]
    assert "24" in n["refusal"]


def test_size_one_dims_and_the_shape_bug():
    n = t03_numbers()
    assert n["vector_shapes"] == [(3,), (1, 3), (3, 1)]
    assert n["vector_ndims"] == [1, 2, 2]
    assert all(v.numel() == 3 for v in n["vectors"])
    assert n["added_shape"] == (3, 3) and n["added_numel"] == 9
    assert torch.equal(n["added"], n["a"][None, :] + n["a"][:, None])


def test_empty_and_parameter_counts():
    n = t03_numbers()
    assert n["empty_shape"] == (2, 3, 0) and n["empty_numel"] == 0
    fan_in, fan_out = LAYER
    assert n["params"] == {"weight": (fan_out, fan_in), "bias": (fan_out,)}
    assert n["total"] == fan_in * fan_out + fan_out
    assert n["total_bytes"] == n["total"] * torch.empty((), dtype=torch.float32).element_size()


def test_squeeze_flatten_and_scalars():
    n = t03_numbers()
    assert "only one dimension can be inferred" in n["two_inferred"]
    assert n["squeezed"] == (3, 4) and n["squeeze0"] == (3, 1, 4)
    assert n["squeeze1"] == (1, 3, 1, 4) and n["unsqueeze_last"] == (1, 3, 1, 4, 1)
    assert n["flat"] == (24,) and n["flat1"] == (2, 12)
    assert n["scalar_shape"] == () and n["scalar_ndim"] == 0 and n["scalar_numel"] == 1
    assert "0-d tensor" in n["no_len"] and n["len_x"] == 2


def test_images_and_conv_counts():
    n = t03_numbers()
    assert n["batch_numel"] == 64 * 3 * 32 * 32 and n["batch_flat"] == (64, 3072)
    assert n["batch_bytes"] == 4 * n["batch_numel"]
    assert n["unpacked"] == (64, 3, 32, 32) and n["tail_ok"]
    assert n["conv_weight"] == (16, 3, 3, 3)
    assert n["conv_weight_numel"] == 432 and n["conv_bias_numel"] == 16


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ShapeFilm()
        film.render()
    words = [w for _, w in film.captions]
    n = t03_numbers()
    assert film.poster is not None
    assert any(f"numel {n['numel']}" in w for w in words)
    assert any(f"you get {n['added_numel']} numbers" in w for w in words)
    assert any(f"model size: {n['total']}" in w for w in words)
    assert "Yet numel is 1, not 0. A product of no sizes at all is 1." in words
    assert any(f"{n['total_bytes']} bytes" in w for w in words)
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
            ShapeFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
