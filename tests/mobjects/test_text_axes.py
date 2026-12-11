import math

import numpy as np
import pytest
from manim import Scene, Text, tempconfig

from manim_torch import TextAxes


def test_labels_from_a_mapping_and_from_values():
    axes = TextAxes((0, math.pi), (0, 1.2), x_labels={0: "0", math.pi: "π"}, y_labels=[0.5, 1])
    assert axes.label_texts("x") == ["0", "π"]
    assert axes.label_texts("y") == ["0.5", "1"]


def test_labels_sit_beside_their_value():
    axes = TextAxes((0, 4), (0, 2), x_labels=[3], y_labels=[2])
    tick, label = axes.x_labels[0]
    assert np.allclose(tick.get_center(), axes.x_axis.n2p(3))
    assert label.get_top()[1] < axes.x_axis.n2p(3)[1]
    assert abs(label.get_center()[0] - axes.x_axis.n2p(3)[0]) < 1e-6
    _, ylabel = axes.y_labels[0]
    assert ylabel.get_right()[0] < axes.y_axis.n2p(2)[0]


def test_no_latex_is_used():
    axes = TextAxes((0, 1), (0, 1), x_labels=[0, 1], y_labels=[1])
    labels = [label for _, label in [*axes.x_labels, *axes.y_labels]]
    assert all(isinstance(label, Text) for label in labels)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"x_range": (1, 1), "y_range": (0, 1)}, "x_range"),
        ({"x_range": (0, 1), "y_range": (2, 1)}, "y_range"),
        ({"x_range": (0, 1), "y_range": (0, 1), "x_labels": [2]}, "outside"),
    ],
)
def test_bad_ranges_and_labels(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TextAxes(**kwargs)


def test_label_texts_needs_x_or_y():
    with pytest.raises(ValueError):
        TextAxes((0, 1), (0, 1)).label_texts("z")


def test_plots_like_any_axes():
    class Demo(Scene):
        def construct(self):
            axes = TextAxes((0, math.pi), (0, 1.2), x_labels={math.pi / 2: "π/2"}, y_labels=[1])
            self.add(axes, axes.plot(math.sin, x_range=[0, math.pi]))

    with tempconfig({"dry_run": True, "verbosity": "ERROR"}):
        Demo().render()
