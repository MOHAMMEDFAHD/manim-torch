import contextlib
import io

import numpy as np
import pytest
import torch

from manim_torch import CodePanel, get_theme
from manim_torch.core.snippet import SnippetError

SOURCE = """
    import torch
    A = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
    x = torch.tensor([1.0, 1.0])

    y = A @ x
    print(y)
    print(A.stride())
"""
STEPS = [None, "A sends the basis to its columns", "x = (1, 1)", None, "y = A x", None, None]


def plain(text):
    return text.replace(" ", "")


def test_output_on_screen_is_the_captured_stdout():
    panel = CodePanel(SOURCE, steps=STEPS)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        a = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
        print(a @ torch.tensor([1.0, 1.0]))
        print(a.stride())
    assert panel.result.stdout == out.getvalue()
    assert panel.output_lines == tuple(out.getvalue().splitlines())
    assert [t.text for t in panel.output_text] == [plain(line) for line in panel.output_lines]
    assert torch.equal(panel.result.namespace["y"], torch.tensor([3.0, 1.0]))


def test_notes_sit_beside_their_lines():
    panel = CodePanel(SOURCE, steps=STEPS)
    lines = panel.code.code_lines
    assert len(panel.steps) == len(STEPS)
    for k, note in enumerate(panel.steps):
        if STEPS[k] is None:
            assert len(note) == 0
            continue
        assert note.text == plain(STEPS[k])
        assert note.get_left()[0] > panel.code.background.get_right()[0]
        assert np.isclose(note.get_center()[1], lines[k].get_center()[1], atol=0.06)


def test_focus_moves_the_bar_to_the_line_and_lights_its_note():
    panel = CodePanel(SOURCE, steps=STEPS)
    theme = get_theme()
    assert panel.highlight.get_fill_opacity() == 0
    for line in (4, 0):
        anim = panel.focus(line)
        anim.begin()
        anim.finish()
        expected = panel.code.code_lines[line].get_center()[1]
        assert np.isclose(panel.highlight.get_center()[1], expected, atol=0.06)
    # line 3 is blank: the bar sits halfway between its neighbours
    anim = panel.focus(3)
    anim.begin()
    anim.finish()
    above, below = panel.code.code_lines[2], panel.code.code_lines[4]
    middle = (above.get_center()[1] + below.get_center()[1]) / 2
    assert np.isclose(panel.highlight.get_center()[1], middle, atol=0.06)
    anim = panel.focus(4)
    anim.begin()
    anim.finish()
    assert panel.highlight.get_fill_opacity() > 0
    assert panel.steps[4].get_color().to_hex().lower() == theme.highlight_color.lower()
    assert panel.steps[2].get_color().to_hex().lower() == theme.muted_text_color.lower()


def test_focus_follows_a_moved_and_scaled_panel():
    panel = CodePanel(SOURCE, steps=STEPS).scale(0.7).shift([2.0, 1.0, 0.0])
    anim = panel.focus(5)
    anim.begin()
    anim.finish()
    assert np.isclose(
        panel.highlight.get_center()[1], panel.code.code_lines[5].get_center()[1], atol=0.05
    )


def test_output_starts_hidden_and_moves_with_the_panel():
    panel = CodePanel(SOURCE)
    assert all(t.get_fill_opacity() == 0 for t in panel.output_text)
    panel.shift([1.0, -1.0, 0.0])
    assert panel.output_text.get_top()[1] < panel.code.get_bottom()[1]
    anim = panel.output()
    anim.begin()
    anim.finish()
    assert all(t.get_fill_opacity() == 1 for t in panel.output_text)


def test_errors():
    with pytest.raises(ValueError, match="one per line"):
        CodePanel("x = 1\ny = 2", steps=["only one"])
    with pytest.raises(SnippetError, match="line 1"):
        CodePanel("1 / 0")
    with pytest.raises(ValueError, match="printed nothing"):
        CodePanel("x = 1").output()
    with pytest.raises(IndexError, match="out of range"):
        CodePanel("x = 1").focus(1)


def test_a_one_line_snippet():
    panel = CodePanel("print(1 + 1)")
    assert panel.output_lines == ("2",)
    anim = panel.focus(0)
    anim.begin()
    anim.finish()
    assert np.isclose(panel.highlight.get_center()[1], panel.code.code_lines[0].get_center()[1])


def test_panels_can_be_copied():
    # Manim copies mobjects for FadeIn, Transform and more.
    panel = CodePanel(SOURCE, steps=STEPS)
    twin = panel.copy()
    assert twin.result is panel.result
    assert twin.output_lines == panel.output_lines
