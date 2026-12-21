import math

import numpy as np
import torch
from manim import tempconfig
from PIL import Image
from t13_sort import SortFilm, t13_numbers


def test_sort_topk_and_stable_ties():
    n = t13_numbers()
    assert n["sorted"].tolist() == [1, 1, 3, 4, 5, 9]
    assert n["order"].tolist() == [1, 3, 0, 2, 4, 5]
    assert n["top_values"].tolist() == [9, 5] and n["top_index"].tolist() == [5, 4]


def test_quantile_against_median():
    n = t13_numbers()
    assert n["quantiles"] == {"0.0": 1.0, "0.3": 2.0, "0.5": 3.5, "1.0": 9.0}
    assert n["median"] == 3.0 and n["kth2"] == 1.0


def test_nan_sampling_and_gradient():
    n = t13_numbers()
    assert math.isnan(n["nan_sorted"][-1]) and math.isnan(n["nan_median"])
    assert n["nanmedian"] == 3.0
    assert n["topk_grad"].tolist() == [0, 0, 0, 0, 1, 1]
    assert np.isclose(float(n["kept_probs"].sum()), 1.0)
    assert int((n["kept_probs"] > 0).sum()) == 3


def test_ranks_rows_and_more_picks():
    n = t13_numbers()
    assert n["ranks"] == [2, 0, 3, 1, 4, 5]
    assert n["grid_values"].tolist() == [[1, 2, 3], [7, 8, 9]]
    assert n["grid_index"] == [[1, 2, 0], [1, 2, 0]] and n["grid_gather_same"]
    assert n["smallest"].tolist() == [1, 1] and n["kth2"] == 1
    assert n["descending"].tolist() == [9, 5, 4, 3, 1, 1]
    assert "out of range" in n["too_many"]


def test_interpolation_modes_and_router():
    n = t13_numbers()
    assert n["quartiles"] == [1.5, 3.5, 4.75]
    assert n["modes"] == {
        "linear": 3.5,
        "lower": 3.0,
        "higher": 4.0,
        "midpoint": 3.5,
        "nearest": 3.0,
    }
    assert n["modes"]["lower"] == n["median"]
    assert n["experts"] == [[0, 2], [2, 3], [3, 1]]
    assert torch.allclose(n["expert_weights"].sum(-1), torch.ones(3, dtype=torch.float64))


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = SortFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "The straight line between their tops gives 2." in words
    assert "With an even count, median() gives the lower middle value: 3." in words
    assert any(w.startswith("Sorting indices does that for every value") for w in words)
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
            SortFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
