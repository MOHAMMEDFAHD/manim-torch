import math

import numpy as np
import pytest
import torch
from l01_dot_product import KEYS, QUERY, STRETCH, TURN_ANGLES, A, B, DotProductFilm, l01_numbers
from manim import tempconfig
from PIL import Image


def test_parts_and_shadow_agree():
    n = l01_numbers()
    assert n["dot"] == sum(x * y for x, y in zip(A, B, strict=True)) == 6.0
    # |a| * shadow and |a| |b| cos(theta) give the same number.
    assert n["norm_a"] * n["shadow"] == pytest.approx(n["dot"])
    assert n["norm_a"] * n["norm_b"] * n["cos"] == pytest.approx(n["dot"])
    assert n["cos"] == pytest.approx(math.cos(math.pi / 4))


def test_turning_b_changes_the_sign():
    n = l01_numbers()
    positive, zero, negative = n["turned_dots"]
    assert TURN_ANGLES == (45.0, 90.0, 135.0)
    assert positive > 0 > negative
    assert zero == pytest.approx(0.0, abs=1e-6)  # zero up to rounding, as the film says
    assert zero != 0.0  # and not exactly zero, which the film says too
    for v in n["turned"]:
        assert torch.linalg.vector_norm(v).item() == pytest.approx(n["norm_b"])


def test_length_changes_the_dot_product_but_not_the_cosine():
    n = l01_numbers()
    assert n["long_dot"] == pytest.approx(STRETCH * n["dot"])
    assert n["long_cos"] == pytest.approx(n["cos"])
    assert n["unit_dot"] == pytest.approx(n["cos"])


def test_zero_vector():
    n = l01_numbers()
    assert n["zero_cos"] == 0.0
    assert math.isnan(n["by_hand"])


def test_attention_scores_are_dot_products():
    n = l01_numbers()
    for key, score in zip(KEYS, n["scores"], strict=True):
        assert score == pytest.approx(sum(k * q for k, q in zip(key, QUERY, strict=True)))
    assert sum(n["weights"]) == pytest.approx(1.0)
    assert max(n["weights"]) == n["weights"][int(np.argmax(n["scores"]))]


def test_cross_product():
    n = l01_numbers()
    assert n["cross"] == [0.0, 0.0, 4.0]
    assert n["cross_back"] == [-c for c in n["cross"]]
    assert n["perpendicular"] == (0.0, 0.0)
    assert n["area"] == pytest.approx(n["area_formula"])


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = DotProductFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any("torch.dot agrees: 6." in w for w in words)
    assert any("zero, up to rounding" in w for w in words)
    assert any("grows to 9" in w for w in words)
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
            DotProductFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
