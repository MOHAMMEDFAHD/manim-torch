import numpy as np
import pytest
import torch
from manim import Succession
from torch import nn

from manim_torch import MLPDiagram, get_theme
from manim_torch.core.format import fmt
from manim_torch.core.mlp import mlp_trace


def d10():
    torch.manual_seed(0)
    x, y = torch.randn(4, 3), torch.tensor([0, 2, 1, 2])
    model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 3))
    return model, x[0], int(y[0])


def plain(text):
    return text.replace(" ", "")


def test_layout_and_labels_come_from_the_trace():
    model, x, y = d10()
    net = MLPDiagram(model, x, y)
    trace = mlp_trace(model, x, y)
    assert [len(c) for c in net.neurons] == [3, 5, 3]
    assert [label.text for label in net.values[0]] == [fmt(v) for v in trace.x]
    assert [label.text for label in net.values[1]] == [fmt(v) for v in trace.layers[0].a]
    assert [label.text for label in net.values[2]] == [fmt(v) for v in trace.layers[1].z]
    assert [label.text for label in net.deltas[2]] == [fmt(v) for v in trace.layers[1].delta]
    assert len(net.deltas[0]) == 0
    assert [p.text for p in net.probs] == [plain(f"p = {fmt(v)}") for v in trace.probs]
    # labels sit in their circles and fit inside
    for group, column in zip(net.values, net.neurons, strict=True):
        for label, circle in zip(group, column, strict=True):
            assert np.allclose(label.get_center(), circle.get_center())
            assert label.width < circle.width


def test_edges_follow_the_weights():
    model, x, y = d10()
    net = MLPDiagram(model, x, y)
    w = mlp_trace(model, x, y).layers[1].weight
    theme = get_theme()
    i, j = divmod(int(w.abs().argmax()), w.shape[1])
    thickest = net.edge(1, i, j)
    assert thickest.get_stroke_width() == max(e.get_stroke_width() for e in net.edges[1])
    for i in range(3):
        for j in range(5):
            line = net.edge(1, i, j)
            expected = theme.forward_color if w[i, j] >= 0 else theme.error_color
            assert line.get_stroke_color().to_hex().lower() == expected.lower()
            # from hidden neuron j to output neuron i
            assert line.get_start()[0] < line.get_end()[0]
            assert np.isclose(
                np.linalg.norm(line.get_start() - net.neurons[1][j].get_center()), 0.42, atol=0.01
            )


def test_gradient_edges_follow_the_weight_gradients():
    model, x, y = d10()
    net = MLPDiagram(model, x, y)
    grad = mlp_trace(model, x, y).layers[1].weight_grad
    lines = net.gradient_edges(1)
    widths = np.array([line.get_stroke_width() for line in lines]).reshape(3, 5)
    assert np.argmax(widths) == int(grad.abs().argmax())
    assert np.isclose(widths.max(), 5.6)
    assert len(net.weight_edges(1)) == 15


def test_animations_have_one_step_per_layer():
    model, x, y = d10()
    net = MLPDiagram(model, x, y)
    forward = net.forward_animation()
    backward = net.backward_animation()
    assert isinstance(forward, Succession)
    # input, then (flash, values) per linear layer, then probabilities
    assert len(forward.animations) == 1 + 2 * 2 + 1
    # output deltas, then (flash, deltas) per hidden layer
    assert len(backward.animations) == 1 + 2 * 1


def test_too_many_neurons_raise():
    model = nn.Sequential(nn.Linear(3, 9))
    with pytest.raises(ValueError, match="at most 8"):
        MLPDiagram(model, torch.zeros(3), 0)


def test_a_network_with_zero_weights_still_draws():
    model = nn.Sequential(nn.Linear(2, 2))
    with torch.no_grad():
        model[0].weight.zero_()
    net = MLPDiagram(model, torch.ones(2), 0)
    assert {line.get_stroke_width() for line in net.edges[0]} == {0.6}


def test_labels_start_hidden_and_move_with_the_drawing():
    model, x, y = d10()
    net = MLPDiagram(model, x, y)
    assert all(label.get_fill_opacity() == 0 for label in net.values[1])
    net.scale(1.3).shift([2.0, -1.0, 0.0])
    for label, circle in zip(net.values[1], net.neurons[1], strict=True):
        assert np.allclose(label.get_center(), circle.get_center())
    for p, circle in zip(net.probs, net.neurons[2], strict=True):
        assert p.get_left()[0] > circle.get_right()[0]
        assert np.isclose(p.get_center()[1], circle.get_center()[1])


def test_show_and_hide_labels():
    model, x, y = d10()
    net = MLPDiagram(model, x, y)
    show = net.show_labels(net.values[0])
    show.begin()
    show.finish()
    assert all(label.get_fill_opacity() == 1 for label in net.values[0])
    hide = net.hide_labels(net.values[0])
    hide.begin()
    hide.finish()
    assert all(label.get_fill_opacity() == 0 for label in net.values[0])
