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


def test_defaults_negative_indices_and_edges():
    n = t06_numbers()
    assert n["parts"]["x[3:]"]["offset"] == 3
    assert n["parts"]["x[:4]"]["values"] == [0, 1, 2, 3]
    assert n["parts"]["x[::2]"]["stride"] == (2,)
    assert n["tail"] == [7, 8, 9] and n["tail_offset"] == 7
    assert n["last_value"] == 9 and n["last_shape"] == ()
    assert n["past_end"] == [5, 6, 7, 8, 9] and n["empty_shape"] == (0,)
    assert n["zeroed"][:6] == [0, 1, 0, 0, 0, 5]


def test_clone_owns_its_memory():
    n = t06_numbers()
    assert not n["y_contiguous"]
    assert n["clone_stride"] == (1,) and n["clone_contiguous"]
    assert not n["clone_shared"]


def test_two_d_address_by_hand():
    n = t06_numbers()
    assert n["sub"].tolist() == [[4, 6], [8, 10]]
    assert n["sub_stride"] == (4, 2) and n["sub_offset"] == 4
    assert n["sub11_address"] == 10 and n["sub11"] == 10
    assert n["select"] == [4, 5, 6, 7]
    assert n["ellipsis_shape"] == (2, 3) and n["ellipsis_same"]
    assert n["last_step_shape"] == (2, 3) and n["last_step_offset"] == 12
    assert n["last_step_shared"]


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
    assert "4 plus 4 plus 2 is 10." in words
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
