import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from manim_torch.core.graph_layout import graph_layout, layered_layout
from manim_torch.core.recorder import OpRecorder


def test_d08_graph_columns():
    x = torch.tensor(2.0, requires_grad=True)
    w = torch.tensor(3.0, requires_grad=True)
    with OpRecorder(names={"x": x, "w": w}) as rec:
        torch.sin(x * w) + x
    layout = graph_layout(rec.graph)
    assert layout.column == {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}
    xs = [layout.position[n][0] for n in range(5)]
    assert xs == sorted(xs)


def test_columns_are_centred():
    layout = layered_layout([0, 1, 2], [(0, 2), (1, 2)], y_gap=1.0)
    assert layout.position[0][1] == -layout.position[1][1]
    assert layout.position[2][1] == 0


def test_bad_graphs_raise():
    with pytest.raises(ValueError, match="cycle"):
        layered_layout([0, 1], [(0, 1), (1, 0)])
    with pytest.raises(ValueError, match="isn't in the graph"):
        layered_layout([0], [(0, 7)])


def test_long_chains_need_no_recursion():
    n = 3000
    assert layered_layout(range(n), [(i, i + 1) for i in range(n - 1)]).column[n - 1] == n - 1


@st.composite
def dags(draw):
    n = draw(st.integers(1, 12))
    edges = [
        (a, b) for b in range(n) for a in range(b) if draw(st.booleans()) and draw(st.booleans())
    ]
    return n, edges


@given(dags())
def test_every_edge_points_right_and_positions_are_unique(dag):
    n, edges = dag
    layout = layered_layout(range(n), edges)
    for a, b in edges:
        assert layout.column[a] < layout.column[b]
    assert len(set(layout.position.values())) == n


@given(dags())
def test_layout_is_the_same_every_time(dag):
    n, edges = dag
    assert layered_layout(range(n), edges) == layered_layout(range(n), edges)
