import numpy as np
from l09_solve import SolveFilm, l09_numbers
from manim import tempconfig
from PIL import Image


def test_rows_columns_and_inverse_agree():
    n = l09_numbers()
    assert np.allclose(n["x"], [0.8, 1.4])
    assert np.allclose(n["inv_b"], n["x"])
    assert n["inverse_ok"]


def test_solve_beats_inv_on_the_hilbert_matrix():
    n = l09_numbers()
    assert n["residual_solve"] < 1e-14
    assert n["residual_inv"] > 1e4 * n["residual_solve"]
    assert n["error_inv"] > n["error_solve"]


def test_nearly_parallel_and_singular():
    n = l09_numbers()
    assert (n["near_x"], n["moved_x"]) == ([1.0, 1.0], [0.0, 2.0])
    assert n["near_cond"] > 400
    assert "singular" in n["solve_error"]
    assert n["solve_ex_info"] != 0


def test_batches_triangles_and_ridge():
    n = l09_numbers()
    assert n["batched_shape"] == (1000, 3) and n["batched_ok"]
    assert n["triangular"] == [1.0, 1.0, 1.0]
    assert np.allclose(n["ridge"], n["true_w"], atol=0.05)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = SolveFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Only one point is on both: where they cross, x = (0.8, 1.4)." in words
    assert "x jumps from (1, 1) to (0, 2)." in words
    assert any(w.startswith("inv(A) @ b leaves a residual") for w in words)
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
            SolveFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
