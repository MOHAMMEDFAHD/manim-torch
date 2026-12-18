import numpy as np
from manim import tempconfig
from PIL import Image
from t17_dtypes import DtypeFilm, t17_numbers


def test_promotion_by_family():
    n = t17_numbers()
    assert n["int_plus_float"] == "float32" and n["default"] == "float32"
    assert n["int_plus_float_values"] == [2.5, 3.5]
    assert n["int64_f16"] == "float16"
    assert n["f16_bf16"] == "float32" and n["u8_i8"] == "int16"
    assert n["bool_bool"] is True and n["bool_bool_dtype"] == "bool"
    assert n["bool_int"] == "int64"


def test_spacing_of_16_bit_floats():
    n = t17_numbers()
    assert n["finfo"]["float16"]["max"] == 65504
    assert n["finfo"]["bfloat16"]["eps"] == 2**-7 and n["finfo"]["float16"]["eps"] == 2**-10
    assert n["f16_1000"] == 1000.5
    assert n["bf16_1000"] == 1000 and n["bf16_1003"] == 1004


def test_zero_dim_rule_and_overflow():
    n = t17_numbers()
    assert n["zero_dim"] == "int8" and n["zero_dim_value"] == -23
    assert n["one_dim"] == "int64" and n["one_dim_value"] == 1001
    assert n["same_cat"] == "float32" and n["new_cat"] == "float64"
    assert n["f16_big"] == float("inf") and n["f16_big_dtype"] == "float16"


def test_division_casts_and_scaling():
    n = t17_numbers()
    assert n["divide"] == [1.5] and n["divide_dtype"] == "float32"
    assert n["floor_div"] == [1, -2]
    assert "can't be cast" in n["in_place"]
    assert not n["can_cast_down"] and n["can_cast_up"]
    assert n["truncated"] == [-1, 2]
    assert n["tiny_grad"] == 0 and n["scaled_grad"] > 0
    assert np.isclose(n["unscaled"], 1e-8, rtol=1e-3)


def test_film_runs_and_says_what_pytorch_computed():
    with tempconfig(
        {"dry_run": True, "quality": "low_quality", "disable_caching": True, "verbosity": "ERROR"}
    ):
        film = DtypeFilm()
        film.render()
    words = [w for _, w in film.captions]
    assert film.poster is not None
    assert "So int64 plus float16 is float16, even though int64 has more bits." in words
    assert any("It wraps around: 1 + 1000 becomes -23." in w for w in words)
    assert any(w.startswith("Add 0.3 to 1000 in float16 and you get 1000.5") for w in words)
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
            DtypeFilm().render()
        png = next((tmp_path / str(run)).rglob("*.png"))
        frames.append(np.asarray(Image.open(png)))
    assert np.array_equal(frames[0], frames[1])
