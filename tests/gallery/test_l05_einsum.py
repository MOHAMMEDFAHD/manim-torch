import numpy as np
import torch
from l05_einsum import EinsumFilm, l05_numbers
from manim import tempconfig
from PIL import Image


def test_matmul_trace_and_one_line_cases():
    n = l05_numbers()
    assert n["c"].tolist() == [[22.0, 28.0], [49.0, 64.0]]
    assert sum(p * q for p, q in n["entry"]) == n["c"][0, 1].item()
    assert n["matmul_same"] and n["tensordot_same"] and n["transpose_same"]
    assert n["trace"] == 15.0 and n["diag"] == [1.0, 5.0, 9.0]
    assert n["dot"] == 50.0
    x, y = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0])
    assert torch.equal(n["outer"], torch.outer(x, y))


def test_attention_keeps_b_and_h():
    n = l05_numbers()
    assert n["scores_shape"] == (2, 4, 16, 16)
    assert n["scores_same"]


def test_the_pairing_order_sets_the_cost():
    n = l05_numbers()
    cheap, dear = sum(n["order_j_first"]), sum(n["order_k_first"])
    assert (cheap, dear) == (400_000, 40_000_000)
    assert n["einsum_left_to_right"] == cheap
    assert n["einsum_reversed"] == dear
    assert n["orders_agree"]
    assert "subscript j has size 2" in n["size_error"]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = EinsumFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Row 0 of A against column 1 of B gives 28." in words
    assert "No leg is left, so the answer is one number: the trace, 15." in words
    assert "Sum j first: A B is only 10 x 10. Total 400,000 FLOPs." in words
    assert "Same answer, 100 times the work. The size of the middle result decides it." in words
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
            EinsumFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
