import math

import numpy as np
from manim import tempconfig
from PIL import Image
from t10_elementwise import ElementwiseFilm, t10_numbers


def test_outputs_keep_the_shape_and_gammaln_hits_its_poles():
    n = t10_numbers()
    outs = n["outputs"]
    assert all(v.shape == n["x"].shape for v in outs.values())
    assert np.isclose(float(outs["torch.special.erf"][3]), math.erf(1.0))
    assert [math.isinf(v) for v in outs["torch.special.gammaln"].tolist()] == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert float(outs["torch.special.ndtr"][2]) == 0.5


def test_the_jacobian_is_diagonal():
    n = t10_numbers()
    assert n["jac_off"] == 0.0
    assert np.allclose(n["jac"].diagonal().tolist(), n["erf_slope"])


def test_xlogy_overflow_and_gelu():
    n = t10_numbers()
    assert math.isnan(n["entropy_log"]) and math.isnan(n["zero_log_zero"])
    assert math.isclose(n["entropy_xlogy"], n["log2"])
    assert math.isinf(n["exp89_f32"]) and math.isfinite(n["exp89_f64"])
    assert math.isnan(n["log_neg"])
    assert n["gelu_ok"] and 0 < n["gelu_tanh_gap"] < 1e-3


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = ElementwiseFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert any(w.endswith("erf(1) = 0.843.") for w in words)
    assert "The entropy comes out nan." in words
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
            ElementwiseFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
