"""T.08 Broadcasting.

Shapes line up from the right. A missing dimension counts as 1, and a size-1
dimension stretches to match the other side, with stride 0, so nothing is
copied in memory.

Render it with:

    manim -qm gallery/t08_broadcasting.py BroadcastingFilm
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    FadeIn,
    FadeOut,
    Line,
    SurroundingRectangle,
    Text,
    Transform,
    VGroup,
)

from _film import Film
from manim_torch import MemoryRibbon, ShapeBadge, TensorGrid, ViewLink, get_theme
from manim_torch.core.broadcast import AxisRole, broadcast_plan
from manim_torch.core.format import fmt

A_SHAPE = (4, 1, 3)
B_SHAPE = (5, 1)
COLUMN_GAP = 1.1


def t08_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    plan = broadcast_plan(A_SHAPE, B_SHAPE)
    shape_result = tuple((torch.ones(A_SHAPE) + torch.ones(B_SHAPE)).shape)

    m = torch.arange(12.0).reshape(4, 3)
    b = torch.tensor([10.0, 20.0, 30.0], requires_grad=True)
    out = m + b
    # A loss whose gradient differs from row to row, so the sum into b shows.
    weights = torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [2.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    (out * weights).sum().backward()
    assert b.grad is not None

    try:
        torch.ones(3) + torch.ones(4)
    except RuntimeError as error:
        message = str(error)
    else:  # pragma: no cover - PyTorch would have to change its rules
        raise AssertionError("(3,) + (4,) should not broadcast")

    return {
        "plan": plan,
        "shape_result": shape_result,
        "m": m,
        "b": b.detach(),
        "b_expanded": b.detach().expand(4, 3),
        "out": out.detach(),
        "grad_out": weights,
        "b_grad": b.grad.clone(),
        "error": message,
    }


class BroadcastingFilm(Film):
    """The T.08 film: the broadcasting rule, stride 0, gradients, and an error."""

    film_id = "t08_broadcasting"
    title = "T.08  Broadcasting"

    def construct(self) -> None:
        """Play the film."""
        n = t08_numbers()
        theme = replace(get_theme(), cell_size=0.5, font_size=20, label_size=18)
        self.rule(n, theme)
        self.stretch(n, theme)
        self.refuse(n, theme)
        self.code(n, theme)

    def shape_row(
        self,
        shape: tuple[int, ...],
        rank: int,
        y: float,
        color: str,
        first_column: int | None = None,
    ) -> VGroup:
        """Write a shape as numbers in columns, one column per dimension.

        By default the shape is right-aligned in ``rank`` columns, the way
        broadcasting lines shapes up.
        """
        theme = get_theme()
        start = rank - len(shape) if first_column is None else first_column
        row = VGroup()
        for k, size in enumerate(shape):
            column = start + k
            x = (column - (rank - 1) / 2) * COLUMN_GAP
            row.add(Text(str(size), font=theme.font, font_size=36, color=color).move_to([x, y, 0]))
        return row

    def rule(self, n: dict[str, Any], theme: Any) -> None:
        """Beats 1 to 3: line the shapes up, pad, and apply the rule."""
        plan = n["plan"]
        rank = len(plan.result)
        a_op, b_op = plan.operands
        y_a, y_b, y_out = 1.6, 0.7, -0.6
        a_row = self.shape_row(a_op.shape, rank, y_a, theme.text_color)
        b_row = self.shape_row(b_op.shape, rank, y_b, theme.text_color)
        names = VGroup(
            Text("a.shape", font=theme.font, font_size=24, color=theme.muted_text_color),
            Text("b.shape", font=theme.font, font_size=24, color=theme.muted_text_color),
        )
        names[0].move_to([-4.2, y_a, 0])
        names[1].move_to([-4.2, y_b, 0])
        self.play(FadeIn(names), FadeIn(a_row), FadeIn(b_row))
        self.say(
            f"Add a of shape {a_op.shape} to b of shape {b_op.shape}. Line them up from the right."
        )

        pad = b_op.padded[: rank - len(b_op.shape)]
        padding = self.shape_row(pad, rank, y_b, theme.highlight_color, first_column=0)
        self.play(FadeIn(padding, shift=RIGHT * 0.6))
        self.say(f"b has fewer dimensions, so it gets a 1 on the left: {b_op.padded}.")

        line = Line([-2.0, 0.1, 0], [2.0, 0.1, 0], color=theme.stroke_color)
        out_name = Text("result", font=theme.font, font_size=24, color=theme.muted_text_color)
        out_name.move_to([-4.2, y_out, 0])
        self.play(Create(line), FadeIn(out_name))
        b_full = VGroup(*padding, *b_row)
        result = self.shape_row(plan.result, rank, y_out, theme.highlight_color)
        for axis in range(rank):
            na, nb, out = a_op.padded[axis], b_op.padded[axis], plan.result[axis]
            box = SurroundingRectangle(
                VGroup(a_row[axis], b_full[axis]), color=theme.highlight_color, buff=0.15
            )
            self.play(Create(box), FadeIn(result[axis]))
            if na == nb:
                words = f"Dim {axis}: both are {na}, so the result is {out}."
            else:
                one, other = ("a", "b") if na == 1 else ("b", "a")
                words = (
                    f"Dim {axis}: {na} and {nb}. The 1 in {one} stretches to match {other}: {out}."
                )
            self.say(words)
            self.play(FadeOut(box), run_time=0.3)
        stretched = [
            k
            for k in range(rank)
            if {AxisRole.STRETCHED, AxisRole.ADDED} & {a_op.roles[k], b_op.roles[k]}
        ]
        if len(stretched) == rank:
            which = "In every dim, one side was 1 and stretched."
        else:
            which = "Stretched: " + ", ".join(f"dim {k}" for k in stretched) + "."
        self.say(
            f"The result has shape {plan.result}, as PyTorch says: {n['shape_result']}. {which}"
        )
        self.play(*(FadeOut(m) for m in (names, a_row, b_row, padding, line, out_name, result)))

    def stretch(self, n: dict[str, Any], theme: Any) -> None:
        """Beats 4 and 5: a row added to a matrix, stride 0, and the gradient."""
        m_grid = TensorGrid(n["m"], theme=theme).move_to([-4.3, 1.0, 0])
        b_grid = TensorGrid(n["b_expanded"], theme=theme).move_to([-0.6, 1.0, 0])
        out_grid = TensorGrid(n["out"], theme=theme).move_to([3.4, 1.0, 0])
        plus = Text("+", font=theme.font, font_size=40, color=theme.text_color)
        plus.move_to([-2.45, 1.0, 0])
        equals = Text("=", font=theme.font, font_size=40, color=theme.text_color)
        equals.move_to([1.4, 1.0, 0])

        repeats = b_grid.repeated_cells()
        repeat_set = {c.index for c in repeats}
        real = [b_grid.cell(*c.index) for c in b_grid.layout.cells if c.index not in repeat_set]
        for cell in repeats:
            cell.set_opacity(0)
        self.play(FadeIn(m_grid), FadeIn(plus), *(FadeIn(c) for c in real))
        self.say("Now a matrix of shape (4, 3) plus a vector b of shape (3,).")

        ghosts = []
        for cell in repeats:
            target = cell.copy().set_opacity(theme.ghost_opacity)
            cell.move_to(b_grid.cell(0, cell.index[1]).get_center())
            ghosts.append(Transform(cell, target))
        self.play(*ghosts, run_time=1.5)
        self.say("b's one row is repeated down to fill 4 rows. The faint rows are not new data.")

        ribbon = MemoryRibbon(n["b"], theme=theme).move_to([-0.6, -1.9, 0])
        link = ViewLink(b_grid, ribbon, theme=theme)
        badge = ShapeBadge(n["b_expanded"], theme=theme).move_to([0, 3.0, 0])
        self.play(FadeIn(ribbon.cells), FadeIn(badge))
        self.play(Create(link), run_time=1.5)
        stride = n["b_expanded"].stride()
        self.say(
            f"Its strides are {stride}: stride 0 down the rows, so all 12 cells "
            f"read the same {n['b'].numel()} numbers."
        )
        self.mark_poster()

        self.play(FadeIn(equals), FadeIn(out_grid))
        self.say("Each row of the result adds the same b. Nothing was copied to do it.")
        self.play(FadeOut(link), FadeOut(ribbon.cells), FadeOut(badge))

        # Backward: the gradient of the repeats adds up into b.
        grad_theme = replace(theme, float_color=theme.gradient_color)
        grad_grid = TensorGrid(n["grad_out"], theme=grad_theme).move_to(out_grid)
        grad_name = Text(
            "gradient of the result", font=theme.font, font_size=22, color=theme.gradient_color
        )
        grad_name.next_to(grad_grid, UP, buff=0.25)
        self.play(FadeOut(out_grid), FadeOut(equals), FadeIn(grad_grid), FadeIn(grad_name))
        self.say("Going backward, each of the 4 rows gets its own gradient.")

        b_grad = TensorGrid(n["b_grad"], theme=grad_theme).move_to([-0.6, -1.9, 0])
        b_grad_name = Text("b.grad", font=theme.font, font_size=22, color=theme.gradient_color)
        b_grad_name.next_to(b_grad, LEFT, buff=0.3)
        falling = []
        for place in grad_grid.layout.cells:
            piece = grad_grid.cell(*place.index).copy()
            falling.append((piece, b_grad.cell(place.index[1]).get_center()))
        self.add(*(p for p, _ in falling))
        self.play(
            *(p.animate.move_to(target).set_opacity(0.0) for p, target in falling),
            FadeIn(b_grad),
            FadeIn(b_grad_name),
            run_time=2,
        )
        sums = "(" + ", ".join(fmt(v) for v in n["b_grad"]) + ")"
        self.say(f"But b has only one row, so the 4 rows add up into it: b.grad is {sums}.")
        self.play(
            *(FadeOut(x) for x in (m_grid, plus, b_grid, grad_grid, grad_name, b_grad, b_grad_name))
        )

    def refuse(self, n: dict[str, Any], theme: Any) -> None:
        """Beat 6: shapes that do not broadcast."""
        a_row = self.shape_row((3,), 1, 1.2, theme.text_color)
        b_row = self.shape_row((4,), 1, 0.3, theme.text_color)
        box = SurroundingRectangle(VGroup(a_row, b_row), color=theme.error_color, buff=0.2)
        message = Text(n["error"], font=theme.font, font_size=22, color=theme.error_color)
        if message.width > 12:
            message.scale_to_fit_width(12)
        message.move_to([0, -0.9, 0])
        self.play(FadeIn(a_row), FadeIn(b_row))
        self.play(Create(box), FadeIn(message))
        self.say("Shapes (3,) and (4,): 3 and 4 differ, and neither is 1. PyTorch refuses.")
        self.play(FadeOut(a_row), FadeOut(b_row), FadeOut(box), FadeOut(message))

    def code(self, n: dict[str, Any], theme: Any) -> None:
        """The same facts in code."""
        stride = tuple(n["b_expanded"].stride())
        lines = VGroup(
            Text("(torch.ones(4, 1, 3) + torch.ones(5, 1)).shape", font="Monospace", font_size=24),
            Text(f"# torch.Size({list(n['shape_result'])})", font="Monospace", font_size=24),
            Text(f"b.expand(4, 3).stride()   # {stride}", font="Monospace", font_size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        lines.set_color(theme.text_color)
        self.play(FadeIn(lines, shift=RIGHT * 0.2))
        self.say("Line up from the right, stretch the 1s, and remember: stride 0, no copies.")
        self.wait(1)
