import numpy as np
from l02_outer import OuterFilm, l02_numbers
from manim import tempconfig
from PIL import Image


def test_outer_product_and_rank():
    n = l02_numbers()
    assert n["outer"].tolist() == [[2, 0, -1, 1], [4, 0, -2, 2], [6, 0, -3, 3]]
    assert n["rank"] == 1 and n["zero_rank"] == 0 and n["two_rank"] == 2
    assert n["plane"] == [[1, -1], [2, -2]] and n["plane_rank"] == 1
    for image, k in zip(n["images"], n["b_dot_x"], strict=True):
        assert np.allclose(image, [k * 1.0, k * 2.0])


def test_the_star_is_not_the_outer_product():
    n = l02_numbers()
    assert "(3)" in n["times_error"] and "(4)" in n["times_error"]
    assert "1-D" in n["two_d_error"]
    assert n["broadcast_same"] and n["einsum_same"]


def test_matmul_gradient_and_lora():
    n = l02_numbers()
    assert n["mn"] == [[19, 22], [43, 50]]
    assert np.allclose(np.add(*n["pieces"]), n["mn"])
    assert np.allclose(n["error"], [-1.5, 2, -3.5])
    assert n["grad_is_outer"] and n["grad_rank"] == 1
    assert np.allclose(n["grad"], np.outer(n["error"], [1, 0, 2, -1]))
    assert n["full_numbers"] == 16_777_216 and n["lora_numbers"] == 65_536


def test_kron():
    n = l02_numbers()
    assert n["kron"].tolist() == [[1, 1, 2, 2], [1, -1, 2, -2], [0, 0, -1, -1], [0, 0, -1, 1]]
    assert n["kron_shape"] == (4, 4)
    assert n["kron_eye"] == [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]
    assert n["kron_vec_same"] and n["mixed"]
    assert n["big_entries"] == 10**8 and n["big_bytes"] == 4 * 10**8


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = OuterFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Cell (0, 0) takes a[0] times b[0]: 1 times 2 is 2." in words
    assert any(w.endswith("PyTorch measures the rank: 1.") for w in words)
    assert any(w.startswith("A[0, 0] = 1 opens into a block") for w in words)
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
            OuterFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
