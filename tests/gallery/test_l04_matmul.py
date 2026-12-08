import numpy as np
import torch
from l04_matmul import CHAIN, A, B, MatmulFilm, l04_numbers
from manim import tempconfig
from PIL import Image


def test_each_entry_is_a_row_against_a_column():
    n = l04_numbers()
    a, b = torch.tensor(A), torch.tensor(B)
    assert n["c"].tolist() == [[2.0, 1.0], [-3.0, 5.0]]
    for (i, j), (pairs, total) in n["cells"].items():
        assert pairs == list(zip(a[i].tolist(), b[:, j].tolist(), strict=True))
        assert total == sum(x * y for x, y in pairs)
    assert n["same"] and n["rows_dot_columns"]
    assert "(2x3 and 2x3)" in n["mismatch"]


def test_order_matters_and_grouping_does_not():
    n = l04_numbers()
    assert n["rs"].tolist() == [[0.0, -1.0], [1.0, 1.0]]
    assert n["sr"].tolist() == [[1.0, -1.0], [1.0, 0.0]]
    assert not n["commute"]
    assert n["grouping"]
    # * is entry by entry, so it is neither product.
    assert n["entrywise"].tolist() == (n["s"] * n["r"]).tolist()
    assert not torch.equal(n["entrywise"], n["rs"])


def test_one_dimensional_arguments():
    n = l04_numbers()
    assert n["vv"].shape == () and n["vv"].item() == 14.0
    assert n["av"].tolist() == [5.0, 11.0]
    assert n["wa"].shape == (3,)


def test_batches():
    n = l04_numbers()
    assert n["bmm_shape"] == (4, 2, 2)
    assert n["bmm_slices"] and n["baddbmm"]
    assert "batch2" in n["bmm_error"]
    assert n["wide_shape"] == (10, 3, 4, 6)
    assert n["linear_shape"] == (32, 128)
    assert n["addmm"]
    assert n["scores_shape"] == (2, 4, 6, 6)


def test_cost_is_2mnk_and_multi_dot_picks_the_cheap_grouping():
    n = l04_numbers()
    assert n["c_flops"] == 2 * 2 * 2 * 3
    (p, q), (_, r), (_, s) = CHAIN
    assert n["left_flops"] == 2 * p * q * r + 2 * p * r * s
    assert n["right_flops"] == 2 * q * r * s + 2 * p * q * s
    assert n["multi_flops"] == min(n["left_flops"], n["right_flops"])
    assert n["chain_same"]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = MatmulFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "That number is C[0, 0] = 2." in words
    assert "Row 1 of A against column 1 of B gives C[1, 1] = 5." in words
    assert any("R @ S = [[0, -1], [1, 1]]" in w for w in words)
    assert any("(10, 3, 4, 6): 30 products" in w for w in words)
    assert "15000 flops against 150000: 10 times the work." in words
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
            MatmulFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
