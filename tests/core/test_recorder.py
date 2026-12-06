import copy

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from manim_torch.core.recorder import OpRecorder


def record_d08(x_value=2.0, w_value=3.0):
    x = torch.tensor(x_value, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(w_value, dtype=torch.float64, requires_grad=True)
    with OpRecorder(names={"x": x, "w": w}) as rec:
        y = torch.sin(x * w) + x
    return rec.graph, x, w, y


def test_records_leaves_and_operations_in_order():
    graph, *_ = record_d08()
    assert [(n.name, n.inputs) for n in graph] == [
        ("x", ()),
        ("w", ()),
        ("mul", (0, 1)),
        ("sin", (2,)),
        ("add", (3, 0)),
    ]
    assert [n.is_leaf for n in graph] == [True, True, False, False, False]
    assert graph.edges == [(0, 2), (1, 2), (2, 3), (3, 4), (0, 4)]
    assert graph.node(2).grad_fn == "MulBackward0"


def test_leaves_are_the_named_inputs():
    graph, *_ = record_d08()
    assert [n.name for n in graph.leaves()] == ["x", "w"]


def test_calls_without_tensor_results_are_not_recorded():
    a = torch.ones(2, 3)
    with OpRecorder() as rec:
        assert a.dim() == 2
        assert a.tolist() == [[1.0] * 3] * 2
    assert len(rec.graph) == 0


def test_values_equal_a_plain_run():
    graph, x, w, y = record_d08()
    assert graph.node(2).value.item() == (x * w).item()
    assert graph.node(4).value.item() == y.item()
    assert graph.find(y).id == 4


def test_gradients_are_the_ones_autograd_computes():
    graph, x, w, y = record_d08()
    graph.backward(y)
    gx, gw = torch.autograd.grad(y, [x, w])
    assert graph.node(0).grad.item() == gx.item()
    assert graph.node(1).grad.item() == gw.item()
    assert round(gx.item(), 4) == 3.8805
    assert graph.node(4).grad.item() == 1.0


def test_graph_matches_autograds_own_graph():
    graph, *_ = record_d08()
    graph.check_against_autograd()


def test_mismatch_with_autograd_is_reported():
    graph, *_ = record_d08()
    graph.nodes[3].inputs = (1,)  # pretend sin was computed from w
    with pytest.raises(ValueError, match="disagrees with autograd"):
        graph.check_against_autograd()


def test_unnamed_leaves_and_constants():
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    with OpRecorder() as rec:
        b = a * 2
        c = b + torch.ones(2)
    names = [n.name for n in rec.graph]
    assert names[0] == "input 0"
    assert "ones" in names
    assert rec.graph.find(c).name == "add"
    rec.graph.check_against_autograd()  # the constant has no autograd node


def test_calls_returning_several_tensors_record_each():
    t = torch.tensor([[1.0, 5.0], [3.0, 2.0]], requires_grad=True)
    with OpRecorder(names={"t": t}) as rec:
        m, _ = torch.max(t, dim=0)
        s = (m * 2).sum()
    assert [n.name for n in rec.graph][:3] == ["t", "max[0]", "max[1]"]
    rec.graph.backward(s)
    assert rec.graph.node(0).grad.tolist() == [[0.0, 2.0], [2.0, 0.0]]
    assert rec.graph.node(2).grad is None


def test_calls_that_hand_back_their_input_are_skipped():
    a = torch.ones(3)
    with OpRecorder() as rec:
        a.contiguous()
    assert len(rec.graph) == 0


def test_in_place_operations_are_refused():
    a = torch.ones(3, requires_grad=True)
    with pytest.raises(ValueError, match="in-place"), OpRecorder():
        b = a * 1
        b.add_(1)


def test_getters_are_not_recorded():
    a = torch.ones(2, 3)
    with OpRecorder() as rec:
        _ = a.shape
    assert len(rec.graph) == 0


def test_backward_errors():
    graph, *_ = record_d08()
    with pytest.raises(ValueError, match="not in the recorded graph"):
        graph.backward(torch.tensor(1.0))
    v = torch.ones(3, requires_grad=True)
    with OpRecorder() as rec:
        z = v * 2
    with pytest.raises(ValueError, match="one element"):
        rec.graph.backward(z)


@given(
    st.floats(-3, 3, allow_nan=False),
    st.floats(-3, 3, allow_nan=False),
    st.lists(
        st.sampled_from(["sin", "exp", "mul", "add", "tanh", "square"]), min_size=1, max_size=6
    ),
)
def test_random_chains_match_autograd(x0, w0, steps):
    x = torch.tensor(x0, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    with OpRecorder(names={"x": x, "w": w}) as rec:
        y = x
        for step in steps:
            if step == "mul":
                y = y * w
            elif step == "add":
                y = y + x
            elif step == "square":
                y = y * y
            else:
                y = getattr(torch, step)(y)
        out = y.sum()
    rec.graph.check_against_autograd()
    rec.graph.backward(out)
    gx, gw = torch.autograd.grad(out, [x, w], allow_unused=True)
    by_name = {n.name: n for n in rec.graph}
    # Exactly equal, where nan (from exp overflowing) matches nan.
    same = {"rtol": 0, "atol": 0, "equal_nan": True}
    torch.testing.assert_close(by_name["x"].grad, gx, **same)
    if gw is None:
        assert "w" not in by_name  # w was never used, so it has no node
    else:
        torch.testing.assert_close(by_name["w"].grad, gw, **same)


def test_deep_copies_share_the_nodes():
    graph, *_ = record_d08()
    copied = copy.deepcopy(graph)
    assert copied is not graph
    assert all(a is b for a, b in zip(copied, graph, strict=True))
