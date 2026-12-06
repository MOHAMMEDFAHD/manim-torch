import numpy as np
import pytest
import torch
from manim import Succession, Wait

from manim_torch import CompGraph, OpRecorder, get_theme
from manim_torch.core.graph_layout import graph_layout


def plain(text):
    # Manim's Text drops spaces from .text, so compare without them.
    return text.replace(" ", "")


def d08_graph():
    x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    with OpRecorder(names={"x": x, "w": w}) as rec:
        y = torch.sin(x * w) + x
    return rec.graph, y


def test_boxes_show_names_and_pytorch_values():
    graph, y = d08_graph()
    drawing = CompGraph(graph)
    assert [b.label.text for b in drawing.boxes.values()] == ["x", "w", "mul", "sin", "add"]
    assert drawing.box("sin").value.text == "-0.279"
    assert drawing.box(4).value.text == f"{y.item():.3g}"


def test_arrows_run_from_input_to_node_and_point_right():
    graph, _ = d08_graph()
    drawing = CompGraph(graph)
    assert set(drawing.arrows) == set(graph.edges)
    for (a, b), arrow in drawing.arrows.items():
        assert arrow.get_start()[0] < arrow.get_end()[0]
        if (a, b) != (0, 4):
            assert arrow.get_start()[0] >= drawing.boxes[a].frame.get_right()[0]
            assert arrow.get_end()[0] <= drawing.boxes[b].frame.get_left()[0]


def test_an_arrow_that_skips_columns_arches_over_the_boxes():
    graph, _ = d08_graph()
    drawing = CompGraph(graph)
    skip = drawing.arrows[(0, 4)]  # x goes straight into add
    lowest_middle = min(skip.point_from_proportion(t)[1] for t in (0.3, 0.4, 0.5, 0.6, 0.7))
    for name in ("mul", "sin"):
        assert lowest_middle > drawing.box(name).frame.get_top()[1]


def test_every_arrow_has_the_same_tip():
    graph, _ = d08_graph()
    lengths = {round(a.get_tip().length, 6) for a in CompGraph(graph).arrows.values()}
    assert len(lengths) == 1


def test_boxes_follow_the_layout_and_the_drawing_is_centred():
    graph, _ = d08_graph()
    drawing = CompGraph(graph)
    layout = graph_layout(graph)
    xs = {n: drawing.boxes[n].get_center()[0] for n in layout.column}
    for a in layout.column:
        for b in layout.column:
            if layout.column[a] < layout.column[b]:
                assert xs[a] < xs[b]
    assert np.allclose(drawing.get_center(), 0, atol=1e-6)


def test_leaves_are_filled_and_operations_are_not():
    graph, _ = d08_graph()
    drawing = CompGraph(graph)
    assert drawing.box("x").frame.get_fill_opacity() == get_theme().fill_opacity
    assert drawing.box("mul").frame.get_fill_opacity() == 0


def test_bigger_tensors_show_their_shape():
    a = torch.ones(2, 3, requires_grad=True)
    with OpRecorder(names={"a": a}) as rec:
        s = (a * 2).sum()
    rec.graph.backward(s)
    drawing = CompGraph(rec.graph)
    assert drawing.box("a").value.text == plain("shape (2, 3)")
    assert drawing.grad_label("a").text == plain("grad shape (2, 3)")


def test_grad_label_reads_the_autograd_gradient():
    graph, y = d08_graph()
    graph.backward(y)
    drawing = CompGraph(graph)
    label = drawing.grad_label("x")
    assert label.text == plain("grad 3.88")
    assert label.get_top()[1] < drawing.box("x").frame.get_bottom()[1]


def test_grad_label_needs_a_gradient():
    graph, _ = d08_graph()
    with pytest.raises(ValueError, match="no gradient"):
        CompGraph(graph).grad_label("x")


def test_unknown_names_and_empty_graphs():
    graph, _ = d08_graph()
    with pytest.raises(KeyError, match="no node"):
        CompGraph(graph).box("relu")
    with OpRecorder() as rec:
        pass
    with pytest.raises(ValueError, match="empty"):
        CompGraph(rec.graph)


def test_tokens_go_one_column_at_a_time():
    graph, _ = d08_graph()
    drawing = CompGraph(graph)
    forward = drawing.forward_tokens()
    backward = drawing.backward_tokens()
    assert isinstance(forward, Succession)
    assert [len(step.animations) for step in forward.animations] == [2, 1, 2]
    assert [len(step.animations) for step in backward.animations] == [2, 1, 2]
    # a dot is hidden until it moves, and again once it arrives
    move = forward.animations[2].animations[0]
    assert move.mobject.get_fill_opacity() == 0
    move.begin()
    move.interpolate(0.5)
    assert move.mobject.get_fill_opacity() == 1
    move.interpolate(1)
    assert move.mobject.get_fill_opacity() == 0
    first_dot = forward.animations[0].animations[0].mobject
    assert first_dot.get_color().to_hex().lower() == get_theme().forward_color.lower()
    back_dot = backward.animations[0].animations[0].mobject
    assert back_dot.get_color().to_hex().lower() == get_theme().gradient_color.lower()
    # the backward dot starts at the head of an arrow into the last column
    backward.animations[0].animations[0].begin()
    heads = [a.get_end() for (_, e), a in drawing.arrows.items() if e == 4]
    assert any(np.allclose(back_dot.get_center(), p, atol=0.05) for p in heads)


def test_a_lone_leaf_has_nothing_to_animate():
    a = torch.ones(1)
    with OpRecorder(names={"a": a}) as rec:
        torch.zeros(1)
    assert isinstance(CompGraph(rec.graph).forward_tokens(), Wait)


def test_drawings_can_be_copied():
    # Manim copies mobjects for FadeOut, Transform and more.
    graph, y = d08_graph()
    graph.backward(y)
    drawing = CompGraph(graph)
    twin = drawing.copy()
    assert twin.box("x").node is drawing.box("x").node
    assert twin.grad_label("x").text == drawing.grad_label("x").text


def test_dots_and_labels_follow_a_moved_and_scaled_drawing():
    graph, y = d08_graph()
    graph.backward(y)
    drawing = CompGraph(graph).scale(1.5).shift([1.0, -0.5, 0.0])
    move = drawing.forward_tokens().animations[0].animations[0]
    move.begin()
    move.interpolate(1 - 1e-9)
    heads = [a.get_end() for (_, e), a in drawing.arrows.items() if e == 2]
    assert any(np.allclose(move.mobject.get_center(), p, atol=0.05) for p in heads)
    plain_label = CompGraph(graph).grad_label("x")
    assert np.isclose(drawing.grad_label("x").height, plain_label.height * 1.5)
