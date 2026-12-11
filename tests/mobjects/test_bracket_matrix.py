import pytest
import torch
from manim import Scene, tempconfig
from manim.animation.composition import AnimationGroup

from manim_torch import BracketMatrix
from manim_torch.core.format import fmt


def test_every_number_is_written_by_fmt():
    values = torch.tensor([[0.104, -1.0 / 3], [2.0e-5, -0.0]])
    m = BracketMatrix(values)
    for i in range(2):
        for j in range(2):
            assert m.text(i, j) == fmt(values[i, j].item() + 0.0)
    assert m.text(1, 1) == "0"


def test_a_vector_is_a_column():
    m = BracketMatrix(torch.tensor([1.0, 2.0, 3.0]))
    assert m.shape == (3, 1)
    assert m.cell(0).get_center()[1] > m.cell(2).get_center()[1]


def test_rows_and_columns_line_up():
    m = BracketMatrix(torch.arange(6.0).reshape(2, 3))
    assert len(m.row(1)) == 3 and len(m.column(2)) == 2
    for j in range(3):
        assert abs(m.cell(0, j).get_center()[0] - m.cell(1, j).get_center()[0]) < 1e-6
    for i in range(2):
        ys = [c.get_center()[1] for c in m.row(i)]
        assert max(ys) - min(ys) < 1e-6


def test_brackets_enclose_the_numbers():
    m = BracketMatrix(torch.randn(3, 3, generator=torch.Generator().manual_seed(0)))
    assert m.brackets.get_left()[0] < m.cells.get_left()[0]
    assert m.brackets.get_right()[0] > m.cells.get_right()[0]
    assert m.brackets.height >= m.cells.height


def test_boxes_follow_the_mask():
    m = BracketMatrix(torch.eye(3))
    boxes = m.boxes(torch.eye(3, dtype=torch.bool))
    assert len(boxes) == 3
    for k, box in enumerate(boxes):
        assert abs(box.get_center()[0] - m.cell(k, k).get_center()[0]) < 1e-6
    with pytest.raises(ValueError):
        m.boxes([[True]])


def test_update_values_keeps_positions():
    m = BracketMatrix(torch.zeros(2, 2))
    before = m.cell(1, 0).get_center().copy()
    animation = m.update_values(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert isinstance(animation, AnimationGroup)
    assert m.text(1, 0) == "3"
    assert (m.cell(1, 0).get_center() == before).all()
    with pytest.raises(ValueError):
        m.update_values(torch.zeros(3, 3))


@pytest.mark.parametrize(
    ("values", "error"),
    [
        ([[1.0]], TypeError),
        (torch.zeros(0), ValueError),
        (torch.zeros(2, 2, 2), ValueError),
        (torch.zeros(2, dtype=torch.complex64), ValueError),
    ],
)
def test_bad_inputs(values, error):
    with pytest.raises(error):
        BracketMatrix(values)


def test_cell_outside_the_matrix():
    with pytest.raises(IndexError):
        BracketMatrix(torch.zeros(2, 2)).cell(2, 0)


def test_a_scene_changes_the_numbers():
    class Demo(Scene):
        def construct(self):
            m = BracketMatrix(torch.zeros(2, 2))
            self.add(m)
            self.play(m.update_values(torch.ones(2, 2)))
            self.add(m.boxes([[True, False], [False, True]]))

    with tempconfig({"dry_run": True, "verbosity": "ERROR"}):
        Demo().render()
