import numpy as np
from manim import tempconfig
from PIL import Image
from t15_unfold import UnfoldFilm, t15_numbers


def test_windows_are_a_view():
    n = t15_numbers()
    assert n["w"].tolist() == [[0, 1, 2], [2, 3, 4], [4, 5, 6]]
    assert n["w_stride"] == (2, 1) and n["w_offset"] == 0
    assert n["w_shared"] and not n["w_contiguous"]
    assert n["w_numel"] == 9 and n["storage_size"] == 7
    assert n["count"] == 3
    assert n["reads"] == {"0": 1, "1": 1, "2": 2, "3": 1, "4": 2, "5": 1, "6": 1}
    assert n["w12_address"] == 4 and n["w12"] == 4.0


def test_step_and_edge_cases():
    n = t15_numbers()
    assert n["step1_shape"] == (5, 3)
    assert n["step3"].tolist() == [[0, 1, 2], [3, 4, 5]]
    assert n["step3_count"] == 2 and n["left_out"] == [6]
    assert "size is 8" in n["too_long"]


def test_writing_and_gradients():
    n = t15_numbers()
    assert n["added"].tolist() == [1, 2, 4, 4, 6, 6, 7]
    assert n["cloned_stride"] == (3, 1) and n["cloned_size"] == 9
    assert n["grad"].tolist() == [1, 1, 2, 1, 2, 1, 1]


def test_as_strided_convolution_and_patches():
    n = t15_numbers()
    assert n["by_hand_same"]
    assert n["bad_need"] == 36 and n["bad_have"] == 28
    assert "36" in n["bad"] and "28" in n["bad"]
    assert n["y"].tolist() == [-1, -3, -3, -1, 2, 4]
    assert n["conv_same"]
    assert n["patches_shape"] == (2, 2, 2, 2)
    assert n["patches_stride"] == (8, 2, 4, 1)
    assert n["patch01"].tolist() == [[2, 3], [6, 7]]
    assert n["patches_shared"]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = UnfoldFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Every cell went up by 1, except two." in words
    assert any(w.startswith("x.grad is [1, 1, 2, 1, 2, 1, 1].") for w in words)
    assert any("y = [-1, -3, -3, -1, 2, 4]" in w for w in words)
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
            UnfoldFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
