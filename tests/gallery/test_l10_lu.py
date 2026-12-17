import numpy as np
from l10_lu import LUFilm, l10_numbers
from manim import tempconfig
from PIL import Image


def test_elimination_by_hand_matches_torch():
    n = l10_numbers()
    assert n["same_as_mine"] and n["plu_ok"]
    assert n["l"].tolist() == [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.25, 0.5, 1.0]]
    assert n["u"].tolist() == [[4.0, 4.0, 8.0], [0.0, 2.0, 2.0], [0.0, 0.0, 1.0]]
    kinds = [s["kind"] for s in n["steps"]]
    assert kinds == ["search", "swap", "eliminate", "eliminate", "search", "eliminate"]


def test_tiny_pivot_needs_the_swap():
    n = l10_numbers()
    assert n["tiny_no_swap"] == [0.0, 1.0]
    assert n["tiny_solve"] == [1.0, 1.0]
    assert n["random_max_l"] == 1.0


def test_determinant_singular_and_reuse():
    n = l10_numbers()
    assert np.isclose(n["det"], n["det_p"] * np.prod(n["diag_u"]))
    assert n["singular_u"][2, 2] == 0 and n["singular_info"] == 3
    assert "U[3,3] is zero" in n["factor_error"]
    assert n["pivots"] == [2, 2, 3]
    assert n["lu_solve_ok"] and n["unpack_ok"]
    assert np.isclose(n["glow_from_u"], n["glow_slogdet"])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = LUFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "It is 4, in row 2. That will be the pivot." in words
    assert "And 0.25 goes into L, in row 3, column 1." in words
    assert "The 1 was lost, and x comes out (0, 1). Far from (1, 1)." in words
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
            LUFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
