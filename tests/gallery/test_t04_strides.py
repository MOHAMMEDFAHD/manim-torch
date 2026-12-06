import numpy as np
import torch
from manim import tempconfig
from PIL import Image
from t04_strides import INDEX, StridesFilm, t04_numbers


def test_numbers_come_from_pytorch():
    n = t04_numbers()
    x = n["x"]
    assert n["strides"] == (12, 4, 1) == x.stride()
    assert n["address"] == n["offset"] + sum(i * s for i, s in zip(INDEX, x.stride(), strict=True))
    assert n["running"][-1] == n["address"]
    assert n["value"] == x.flatten()[n["address"]].item()
    # For a contiguous tensor each stride counts the elements to its right.
    assert n["blocks"] == list(x.stride())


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
