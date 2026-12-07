import numpy as np
import torch
import torch.nn.functional as F
from manim import tempconfig
from PIL import Image
from t04_strides import INDEX, KERNEL, SLICE_INDEX, WINDOW, StridesFilm, t04_numbers


def test_numbers_come_from_pytorch():
    n = t04_numbers()
    x = n["x"]
    assert n["strides"] == (12, 4, 1) == x.stride()
    assert n["address"] == n["offset"] + sum(i * s for i, s in zip(INDEX, x.stride(), strict=True))
    assert n["running"][-1] == n["address"]
    assert n["value"] == x.flatten()[n["address"]].item()
    # For a contiguous tensor each stride counts the elements to its right.
    assert n["blocks"] == list(x.stride())


def test_slices_change_offset_and_strides_not_memory():
    n = t04_numbers()
    x = n["x"]
    assert (n["s_shape"], n["s_stride"], n["s_offset"]) == ((3, 4), (4, 1), 12)
    assert n["s_bytes_in"] == n["s_offset"] * x.element_size()
    a, b = SLICE_INDEX
    assert n["s_address"] == n["s_offset"] + a * 4 + b
    assert n["s_value"] == x.flatten()[n["s_address"]].item()
    assert n["e_stride"] == (4, 2) and not n["e_contiguous"]
    assert n["e_addresses"] == x[0, :, ::2].flatten().tolist()


def test_overlapping_windows_are_a_convolution():
    n = t04_numbers()
    r, w = n["r"], n["w"]
    assert n["w_stride"] == (1, 1)
    assert n["w_rows"] == [r[i : i + WINDOW].tolist() for i in range(len(r) - WINDOW + 1)]
    assert n["w_is_unfold"]
    assert not n["w_map"].is_one_to_one
    assert len(n["w_map"].elements_at(2)) == 3
    k = torch.tensor(KERNEL)
    assert n["windows_out"] == n["conv_out"]
    assert n["conv_out"] == F.conv1d(r[None, None], k[None, None]).flatten().tolist()
    # Measured addresses agree with the stride formula.
    start = w.untyped_storage().data_ptr()
    for index, address in n["w_map"].addresses:
        assert (w[index].data_ptr() - start) // w.element_size() == address


def test_numpy_counts_bytes():
    n = t04_numbers()
    assert n["numpy_strides"] == n["bytes_strides"] == (96, 32, 8)


def test_channels_last_memory_is_nhwc_order():
    n = t04_numbers()
    assert n["y_cl"].stride() == (12, 1, 6, 3)
    assert n["y_cl_storage"] == n["y"].permute(0, 2, 3, 1).flatten().tolist()
    assert torch.equal(n["y_cl"], n["y"])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = StridesFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    n = t04_numbers()
    assert any(f"stored at address {n['address']}" in w for w in words)
    assert any(f"Its strides are {n['strides']}" in w for w in words)
    assert any(f"starting at offset {n['s_offset']}" in w for w in words)
    assert any("PyTorch counts elements" in w for w in words)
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
            StridesFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert frames[0].shape == frames[1].shape
    assert np.array_equal(frames[0], frames[1])
