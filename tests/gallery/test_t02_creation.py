import numpy as np
from manim import tempconfig
from PIL import Image
from t02_creation import CreationFilm, t02_numbers


def test_arange_leaves_the_end_out_and_linspace_keeps_it():
    n = t02_numbers()
    assert n["arange"] == [0.0, 0.25, 0.5, 0.75]
    assert n["linspace"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert np.allclose(n["linspace4"], [0, 1 / 3, 2 / 3, 1])
    assert n["logspace"] == [1.0, 10.0, 100.0, 1000.0]


def test_a_float_step_can_include_the_end():
    n = t02_numbers()
    assert len(n["over"]) == 4 and np.isclose(n["over"][-1], 1.3)
    assert n["over_count"] > 3
    assert len(n["under"]) == 2 and n["under_count"] < 2
    assert np.isclose(n["safe"][-1], 1.3)


def test_counts_dtypes_and_steps():
    n = t02_numbers()
    assert n["arange_count"] == 4
    assert n["ints"] == [0, 1, 2, 3, 4] and n["ints_dtype"] == "int64"
    assert n["floats_dtype"] == "float32"
    assert n["linspace2"] == [0.0, 1.0]
    assert n["logspace2"] == [1.0, 2.0, 4.0, 8.0]
    assert np.allclose(n["scaled"], [1.0, 1.1, 1.2, 1.3])


def test_filling_a_shape():
    n = t02_numbers()
    assert n["eye"].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert n["full"].tolist() == [[7, 7, 7], [7, 7, 7]]
    assert n["zeros_like"].shape == n["x"].shape and n["like_dtype"] == "int64"
    assert n["full_like"].tolist() == [[9, 9, 9], [9, 9, 9]]


def test_edges_and_position_frequencies():
    n = t02_numbers()
    assert "inconsistent with step sign" in n["backwards"]
    assert n["down"] == [5, 4, 3, 2, 1]
    assert n["empty"] == (0,) and n["single"] == [2.0]
    assert n["freqs_match"]
    assert np.allclose(n["waves"][1][:2], [np.sin(1.0), np.sin(0.1)])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = CreationFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "It stops before the end. 4 values, and 1 is not one of them." in words
    assert "But a fourth value lands right on 1.3, the end that should be left out." in words
    assert any("1 divided by 0.25 is 4." in w for w in words)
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
            CreationFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
