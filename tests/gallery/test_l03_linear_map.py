import numpy as np
import torch
from l03_linear_map import LinearMapFilm, l03_numbers
from manim import tempconfig
from PIL import Image


def test_numbers_come_from_pytorch():
    n = l03_numbers()
    assert torch.equal(n["a_at_x"], n["a"] @ n["x"])
    assert n["sum"].total.tolist() == [3.0, 1.0]
    assert [c.tolist() for c in n["map"].columns] == [[2.0, 0.0], [1.0, 1.0]]
    rotation, info, angle = n["rotation"]
    assert angle == 90.0
    assert info.det == torch.linalg.det(rotation).item() == 1.0
    assert n["scaling"][1].det == 0.75
    assert n["projection"][1].rank == 1


def test_film_runs_and_says_what_pytorch_computed():
    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        film = LinearMapFilm()
        film.render()
    words = " ".join(w for _, w in film.captions)
    assert film.poster is not None
    assert "= (3, 1). That is A @ x." in words
    assert "rotation by 90 degrees. det = 1" in words
    assert "The rank is 1" in words
    # the plane ends squashed by the projection, which can't be undone
    assert film.total_matrix.tolist() == l03_numbers()["projection"][1].matrix.tolist()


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
            LinearMapFilm().render()
        frames.append(np.asarray(Image.open(next((tmp_path / str(run)).rglob("*.png")))))
    assert np.array_equal(frames[0], frames[1])
