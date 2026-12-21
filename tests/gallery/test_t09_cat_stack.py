import numpy as np
from manim import tempconfig
from PIL import Image
from t09_cat_stack import CatStackFilm, t09_numbers


def test_cat_and_stack_shapes():
    n = t09_numbers()
    assert tuple(n["cat0"].shape) == (4, 3)
    assert tuple(n["cat1"].shape) == (2, 6)
    assert tuple(n["stack0"].shape) == (2, 2, 3)
    assert n["stack2_shape"] == (2, 3, 2)
    assert n["stack_is_cat"]


def test_split_chunk_and_tensor_split():
    n = t09_numbers()
    assert n["split"] == [[0, 1, 2], [3, 4, 5], [6]]
    assert n["split_view"] and n["cat_copy"]
    assert len(n["chunk4"]) == 3
    assert [len(p) for p in n["tsplit4"]] == [2, 2, 1, 1]


def test_errors_and_batching():
    n = t09_numbers()
    assert "Sizes of tensors must match" in n["errors"]["cat"]
    assert "stack expects each tensor to be equal size" in n["errors"]["stack"]
    assert n["batch_shape"] == (4, 3) and n["batch_is_stack"]
    assert n["skip_shape"] == (1, 128, 8, 8)


def test_uneven_cat_promotion_and_stack_dim1():
    n = t09_numbers()
    assert tuple(n["cat_uneven"].shape) == (3, 3) and n["cat_last_same"]
    assert n["mixed_dtype"] == "float32" and n["mixed_last"] == [0.5, 0.5, 0.5]
    assert n["stack1_row1"] == [[3, 4, 5], [13, 14, 15]]
    assert n["hstack_shape"] == (6,) and n["vstack_shape"] == (2, 3)
    assert n["dstack_shape"] == (1, 3, 2)


def test_split_sizes_loop_and_attention():
    n = t09_numbers()
    assert n["split_sizes"] == [[0, 1], [2, 3, 4, 5], [6]]
    assert "sum exactly to 7" in n["bad_sizes"]
    assert n["loop_copied"] == 5050
    assert n["q_shape"] == (2, 5, 8) and n["qk_offsets"] == (0, 8)
    assert n["q_shared"] and not n["q_contiguous"]


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = CatStackFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "Ask chunk for 4 pieces of 6 numbers: you get 3." in words
    assert any(w.startswith("cat along dim 0") for w in words)
    assert "2 rows plus 1 row: (3, 3). Only the joined axis may differ." in words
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
            CatStackFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
