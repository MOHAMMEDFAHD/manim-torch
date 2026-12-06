import pytest
import torch
from manim import Scene, tempconfig

from manim_torch import MemoryRibbon, ShapeBadge, TensorGrid, ViewLink


def test_badge_text():
    badge = ShapeBadge(torch.zeros(2, 3).T)
    assert badge.summary.strides == (1, 3)
    assert "notcontiguous" in badge.text


def test_badge_follows_a_function_when_refreshed():
    state = {"t": torch.zeros(2, 3)}
    badge = ShapeBadge(lambda: state["t"])
    state["t"] = state["t"].T
    badge.refresh()
    assert badge.summary.shape == (3, 2)
    assert "(1,3)" in badge.text


def test_badge_needs_a_tensor_or_function():
    with pytest.raises(TypeError):
        ShapeBadge([1, 2])


def test_a_scene_using_all_three_runs():
    class Demo(Scene):
        def construct(self):
            t = torch.arange(6).reshape(2, 3)
            state = {"view": t}
            grid = TensorGrid(t).shift([0, 1.5, 0])
            ribbon = MemoryRibbon(t).shift([0, -1.5, 0])
            link = ViewLink(grid, ribbon)
            badge = ShapeBadge(lambda: state["view"])
            self.add(grid, ribbon, link, badge)
            self.play(ribbon.pointer_to(4))
            state["view"] = t.T
            self.play(link.rewire(TensorGrid(t.T).shift([0, 1.5, 0])))
            assert badge.summary.shape == (3, 2)

    settings = {
        "dry_run": True,
        "quality": "low_quality",
        "disable_caching": True,
        "verbosity": "ERROR",
    }
    with tempconfig(settings):
        Demo().render()
