import pytest
from manim import Scene, tempconfig

from manim_torch import CodeLines, get_theme


def test_lines_are_left_aligned_top_to_bottom():
    block = CodeLines("a = 1", "bb = a + 1  # 2", "c")
    lefts = [line.get_left()[0] for line in block]
    assert max(lefts) - min(lefts) < 1e-6
    tops = [line.get_center()[1] for line in block]
    assert tops == sorted(tops, reverse=True)


def test_colours_by_index():
    theme = get_theme()
    block = CodeLines("x", "y", "z", colors={1: theme.error_color, -1: theme.gradient_color})
    assert block.line(0).get_color().to_hex().upper() == theme.text_color.upper()
    assert block.line(1).get_color().to_hex().upper() == theme.error_color.upper()
    assert block.line(2).get_color().to_hex().upper() == theme.gradient_color.upper()


def test_a_wide_block_shrinks_as_one():
    short, long = "x = 1", "y = " + "1 + " * 60 + "1"
    block = CodeLines(short, long, max_width=6)
    assert block.width <= 6 + 1e-6
    alone = CodeLines(short)
    ratio = block.line(0).height / alone.line(0).height
    assert ratio < 1
    assert abs(block.line(1).height / CodeLines(long, max_width=1e9).line(0).height - ratio) < 1e-3


def test_source_keeps_spaces_and_blank_lines():
    block = CodeLines("a  =  1", "", "b")
    assert block.source(0) == "a  =  1"
    assert block.source(1) == ""
    assert len(block) == 3


def test_bad_inputs():
    with pytest.raises(ValueError):
        CodeLines()
    with pytest.raises(ValueError):
        CodeLines("x", colors={3: "#FFFFFF"})


def test_a_scene_shows_it():
    class Demo(Scene):
        def construct(self):
            self.add(CodeLines("torch.ones(2).sum()  # 2"))

    with tempconfig({"dry_run": True, "verbosity": "ERROR"}):
        Demo().render()
