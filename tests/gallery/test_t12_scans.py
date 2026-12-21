import math

import numpy as np
from manim import tempconfig
from PIL import Image
from t12_scans import ScanFilm, t12_numbers


def test_running_total_and_diff():
    n = t12_numbers()
    assert n["total"].tolist() == [3, 4, 8, 9, 14, 23, 25, 31]
    assert len(n["diff"]) == len(n["x"]) - 1
    assert n["diff"].tolist() == n["x"].tolist()[1:]
    assert n["diff_prepend"].tolist() == n["x"].tolist()


def test_parallel_scan_matches_cumsum():
    n = t12_numbers()
    assert len(n["rounds"]) == 4
    assert n["rounds"][-1].tolist() == n["total"].tolist()


def test_other_scans_and_nucleus():
    n = t12_numbers()
    assert n["cummax"].tolist() == [3, 3, 4, 4, 5, 9, 9, 9]
    assert n["cumprod"].tolist() == [1, 2, 6, 24]
    assert all(math.isinf(v) for v in n["naive"])
    assert all(math.isfinite(v) for v in n["stable"].tolist())
    assert n["keep"].tolist() == [True, True, True, True, False]


def test_range_sum_exclusive_and_axes():
    n = t12_numbers()
    assert n["range_sum"] == n["range_direct"] == 19.0
    assert n["exclusive"] == [0, 3, 4, 8, 9, 14, 23, 25]
    assert n["starts"] == [0, 3, 4] and n["ends"] == [3, 4, 8]
    assert n["m_cum0"].tolist() == [[1, 2, 3], [5, 7, 9]]
    assert n["m_cum1"].tolist() == [[1, 3, 6], [4, 9, 15]]
    assert n["to_go"] == [4.0, 3.0, 3.0, 1.0]


def test_counts_and_positions():
    n = t12_numbers()
    assert n["flag_count"] == [1, 1, 2] and n["flag_dtype"] == "int64"
    assert n["positions"] == [-1, -1, 0, 1, 2]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ScanFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "The last bar is the sum of everything: 31." in words
    assert "The first input, 3, has no total before it, so diff drops it." in words
    assert "Subtract: 23 minus 4 is 19, and 4 + 1 + 5 + 9 is 19." in words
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
            ScanFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
