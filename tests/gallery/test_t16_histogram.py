import numpy as np
from manim import tempconfig
from PIL import Image
from t16_histogram import HistogramFilm, t16_numbers


def test_histogram_counts_and_edges():
    n = t16_numbers()
    assert n["hist"] == [2, 4, 4, 2]
    assert n["edges"] == [0, 1, 2, 3, 4]
    assert n["bin_of"][n["x"].index(2.0)] == 2
    assert n["bin_of"][n["x"].index(4.0)] == 3
    assert n["outside_n"] == 13 and n["outside_total"] == 12


def test_density_is_an_area():
    n = t16_numbers()
    assert np.allclose(n["density"], [1 / 6, 1 / 3, 1 / 3, 1 / 6])
    assert np.isclose(n["density_area"], 1)
    assert np.isclose(n["narrow_sum"], 2) and np.isclose(n["narrow_area"], 1)
    assert np.isclose(n["normal_area"], 1, atol=1e-4)


def test_histc_bincount_and_unique():
    n = t16_numbers()
    assert n["histc"] == [2, 4, 4, 2] and n["histc_auto"] == [4, 3, 3, 2]
    assert not n["histc_grad"]
    assert n["bincount"] == [1, 2, 0, 3] and n["bincount_min"] == [1, 2, 0, 3, 0]
    assert n["bincount_w"] == [0.5, 2, 0, 6]
    assert "non-negative" in n["negative"]
    assert n["unique"] == [1, 2, 3] and n["counts"] == [2, 1, 3]
    assert n["inverse"] == [2, 0, 2, 2, 1, 0]
    assert n["runs"] == [3, 1, 3] and n["run_counts"] == [2, 2, 1]


def test_bucketize_and_class_weights():
    n = t16_numbers()
    assert n["bucket_left"] == 1 and n["bucket_right"] == 2
    assert n["search_left"] == 1 and n["search_right"] == 2
    assert n["class_counts"] == [6, 3, 1]
    assert np.allclose(n["class_weights"], [10 / 18, 10 / 9, 10 / 3])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = HistogramFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "The bars grow to the counts: 2, 4, 4, 2." in words
    assert "The heights add up to 2, not 1." in words
    assert any(w.startswith("Put in 2.0, exactly on a boundary.") for w in words)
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
            HistogramFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
