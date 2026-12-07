import re

import numpy as np
import torch
from manim import tempconfig
from PIL import Image
from t01_tensor import DTYPE_STEPS, RANK4, STEPS, TensorFilm, t01_numbers


def _call(line: str) -> torch.Tensor:
    # Each step shows a line of code; run that exact line and compare.
    assert re.fullmatch(r"torch\.[a-z]+\([\w\s.,\[\]()]*\)(\.reshape\([\d, ]+\))?", line), line
    return eval(line, {"torch": torch})


def test_the_code_on_screen_makes_the_tensor_shown():
    for _, line, make in STEPS:
        assert torch.equal(_call(line), make()), line
    for line, make in DTYPE_STEPS:
        shown, made = _call(line), make()
        assert shown.dtype == made.dtype and torch.equal(shown, made), line
    assert torch.equal(_call(RANK4[0]), RANK4[1]())


def test_numbers_come_from_pytorch():
    n = t01_numbers()
    assert n["shapes"] == [(), (3,), (2, 3), (2, 3, 4)]
    assert n["ndims"] == [0, 1, 2, 3] == [len(s) for s in n["shapes"]]
    assert n["numels"] == [1, 3, 6, 24]
    assert n["rank4_ndim"] == 4
    assert n["dtypes"] == ["float32", "int64", "bool"]
    assert n["default_dtype"] == "float32"
    assert n["device"] == "cpu"


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = TensorFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    n = t01_numbers()
    assert any(f"= {n['numels'][3]} numbers" in w for w in words)
    assert any(f"Python floats give {n['default_dtype']}" in w for w in words)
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
            TensorFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
