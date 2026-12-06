from dataclasses import replace

import pytest
import torch

from manim_torch import Theme, get_theme, set_theme


def test_dtype_colors():
    t = Theme()
    assert t.dtype_color(torch.float32) == t.float_color
    assert t.dtype_color(torch.int8) == t.int_color
    assert t.dtype_color(torch.bool) == t.bool_color
    assert t.dtype_color(torch.complex64) == t.complex_color


@pytest.mark.parametrize(
    "change",
    [{"cell_size": 0}, {"digits": 0}, {"max_cells": 0}, {"fill_opacity": 1.5}],
)
def test_bad_values_raise(change):
    with pytest.raises(ValueError):
        Theme(**change)


def test_set_and_get_theme():
    original = get_theme()
    try:
        set_theme(replace(original, digits=2))
        assert get_theme().digits == 2
    finally:
        set_theme(original)


def test_set_theme_needs_a_theme():
    with pytest.raises(TypeError):
        set_theme({"digits": 2})
