import numpy as np
from manim import tempconfig
from PIL import Image
from t06_slicing import SlicingFilm, t06_numbers


def test_the_slice_is_a_view():
    n = t06_numbers()
    assert n["y"].tolist() == [2, 5, 8]
    assert n["y_stride"] == (3,) and n["y_offset"] == 2 and n["count"] == 3
    assert n["shared"]


def test_writing_through_the_view_changes_x():
    n = t06_numbers()
    assert n["x2_after"] == -1
    assert n["written"].tolist()[:4] == [0, 1, -1, 3]


def test_flip_copies_and_negative_steps_fail():
    n = t06_numbers()
    assert "step must be greater than zero" in n["backwards"]
    assert n["flipped"].tolist() == list(range(9, -1, -1))
    assert not n["flip_shared"]


def test_two_d_and_next_token():
    n = t06_numbers()
    assert n["row_shape"] == (4,) and n["row_offset"] == 4
    assert n["col"].tolist() == [1, 5, 9] and n["col_stride"] == (4,)
    assert n["none_shape"] == (3, 1, 4)
    assert n["io_offsets"] == (0, 1) and n["io_shared"]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = SlicingFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Then it hops 3 cells at a time: 2, 5, 8." in words
    assert "Write -1 into y[0], and x[2] changes too. It is the same cell." in words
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
            SlicingFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
