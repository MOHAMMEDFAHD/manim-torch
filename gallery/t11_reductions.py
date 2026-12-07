"""T.11 Reductions along an axis.

Goal: a reduction folds one dimension into a single number for each position
that is left. ``dim`` names the axis that disappears; ``keepdim=True`` keeps
it with size 1, so the result still lines up with the input.

Misunderstandings it corrects: that ``sum(dim=0)`` adds up each row (dim 0 is
the axis that goes away, so it adds down the columns), and that leaving out
``keepdim`` is harmless. On a non-square input it raises an error; on a square
one it gives a wrong answer and no error.

Steps: fold a (2, 3) tensor along dim 0, then dim 1, then everything; mean
with and without keepdim, and the square-matrix bug; max returns values and
indices, and argmax picks a class; variance and its correction; the gradients
of sum and max; per-channel statistics as BatchNorm computes them.

Sources: PyTorch docs for ``torch.sum``, ``torch.mean``, ``torch.max``,
``torch.argmax``, ``torch.var`` (the ``correction`` argument), broadcasting
semantics, and ``nn.BatchNorm2d``. Encyclopedia entry T.11.

Render it with:

    manim -qm gallery/t11_reductions.py ReductionsFilm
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
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import TensorGrid, get_theme
from manim_torch.core.format import fmt

X = ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
# Scores of 2 samples over 3 classes, for max and argmax.
SCORES = ((2.0, 7.0, 1.0), (8.0, 3.0, 5.0))
SEED = 0


def _shape(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "") + ")"


def t11_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X)
    sum0, sum1, total = x.sum(dim=0), x.sum(dim=1), x.sum()
    mean1 = x.mean(dim=1)
    mean1_keep = x.mean(dim=1, keepdim=True)
    centred = x - mean1_keep
    try:
        x - mean1
    except RuntimeError as error:
        mismatch = str(error)
    else:  # pragma: no cover - PyTorch always refuses this one
        raise AssertionError("(2, 3) - (2,) should not broadcast")

    square = torch.arange(9.0).reshape(3, 3)
    wrong = square - square.mean(dim=1)
    right = square - square.mean(dim=1, keepdim=True)

    scores = torch.tensor(SCORES)
    best = scores.max(dim=1)

    row = x[0]
    deviations = (row - row.mean()) ** 2
    var1, var0 = row.var(), row.var(correction=0)

    g = scores.clone().requires_grad_()
    g.sum(dim=1).sum().backward()
    assert g.grad is not None
    sum_grad = g.grad.clone()
    h = scores.clone().requires_grad_()
    h.amax(dim=1).sum().backward()
    assert h.grad is not None
    max_grad = h.grad.clone()

    gen = torch.Generator().manual_seed(SEED)
    batch = torch.randn(8, 3, 4, 4, generator=gen)
    channel_mean = batch.mean(dim=(0, 2, 3), keepdim=True)
    return {
        "x": x,
        "sum0": sum0,
        "sum1": sum1,
        "total": total,
        "mean1": mean1,
        "mean1_keep": mean1_keep,
        "centred": centred,
        "mismatch": mismatch,
        "square": square,
        "wrong": wrong,
        "right": right,
        "scores": scores,
        "max_values": best.values,
        "max_indices": best.indices,
        "row": row,
        "row_mean": row.mean().item(),
        "deviations": deviations,
        "dev_sum": deviations.sum().item(),
        "var1": var1.item(),
        "var0": var0.item(),
        "sum_grad": sum_grad,
        "max_grad": max_grad,
        "batch_shape": tuple(batch.shape),
        "channel_mean": channel_mean,
        "channel_shape": tuple(channel_mean.shape),
    }


class ReductionsFilm(Film):
    """The T.11 film: cells slide together and fold into one number."""

    film_id = "t11_reductions"
    title = "T.11  Reductions along an axis"

    def construct(self) -> None:
        """Play the film."""
        n = t11_numbers()
        theme = replace(get_theme(), cell_size=0.65, font_size=24, label_size=20)
        focus = theme.highlight_color
        grad_color = theme.gradient_color
        x = n["x"]

        def code(text: str, size: float = 24) -> Text:
            return Text(text, font="Monospace", font_size=size, color=theme.text_color)

        def words(text: str, size: float = 24, color: str | None = None) -> Text:
            return Text(text, font=theme.font, font_size=size, color=color or theme.text_color)

        def as_gradient(grid: TensorGrid) -> TensorGrid:
            for cell in grid.cells:
                cell.square.set_stroke(grad_color)
                cell.label.set_color(grad_color)
            return grid

        def listing(values: torch.Tensor) -> str:
            return "[" + ", ".join(fmt(v) for v in values) + "]"

        def fold(grid: TensorGrid, result: TensorGrid, dim: int) -> list[Any]:
            """Slide every cell into the result cell it adds into."""
            moves = []
            for cell in grid.cells:
                i, j = cell.index
                target = result.cell(j if dim == 0 else i).square
                moves.append(cell.copy().animate.move_to(target).set_opacity(0))
            return moves

        # 0. The promise.
        promise = VGroup(
            words("A reduction folds one dimension into one number.", 32),
            words("dim names the axis that disappears.", 26, focus),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(promise))
        self.say("Sum, mean, max and variance all work this way.")
        self.play(FadeOut(promise))

        # 1. x and its axes.
        line = code("x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])").to_edge(UP, buff=1.0)
        grid = TensorGrid(x, theme=theme).move_to(UP * 0.9)
        arrows = grid.axis_arrows()
        self.play(FadeIn(line))
        self.play(FadeIn(grid), FadeIn(arrows))
        self.say("A (2, 3) tensor. dim 0 runs down the rows, dim 1 across the columns.")

        # 2. sum over dim 0: each column folds into one number.
        sum0 = TensorGrid(n["sum0"], theme=theme).move_to(DOWN * 1.1)
        call0 = code("x.sum(dim=0)", 24).next_to(sum0, LEFT, buff=0.8)
        shape0 = words(f"shape {_shape(tuple(n['sum0'].shape))}", 22, focus).next_to(
            sum0, RIGHT, buff=0.8
        )
        column = VGroup(grid.cell(0, 0).square, grid.cell(1, 0).square)
        box = SurroundingRectangle(column, color=focus, buff=0.05)
        self.play(FadeIn(call0), Create(box))
        self.say("sum(dim=0) moves along dim 0: down each column.")
        self.play(*fold(grid, sum0, 0), FadeIn(sum0), run_time=2)
        self.play(FadeIn(shape0))
        c = n["sum0"]
        self.say(
            f"1 + 4 = {fmt(c[0])}, 2 + 5 = {fmt(c[1])}, 3 + 6 = {fmt(c[2])}. "
            "Dim 0 is gone: shape (3,)."
        )
        self.say("So dim=0 does not sum each row. It sums across the rows, one per column.")
        self.play(FadeOut(VGroup(box, call0, sum0, shape0)))

        # 3. sum over dim 1, then everything.
        sum1 = TensorGrid(n["sum1"], theme=theme).move_to(DOWN * 1.1)
        call1 = code("x.sum(dim=1)", 24).next_to(sum1, LEFT, buff=0.8)
        shape1 = words(f"shape {_shape(tuple(n['sum1'].shape))}", 22, focus).next_to(
            sum1, RIGHT, buff=0.8
        )
        row_box = SurroundingRectangle(
            VGroup(*(grid.cell(0, j).square for j in range(3))), color=focus, buff=0.05
        )
        self.play(FadeIn(call1), Create(row_box))
        self.play(*fold(grid, sum1, 1), FadeIn(sum1), run_time=2)
        self.play(FadeIn(shape1))
        self.say(
            f"sum(dim=1) folds each row: 1 + 2 + 3 = {fmt(n['sum1'][0])}, "
            f"4 + 5 + 6 = {fmt(n['sum1'][1])}."
        )
        self.say("Each row became one number, and the two results lie in a row: shape (2,).")
        total = code(f"x.sum()  # {fmt(n['total'])}, shape ()", 24).move_to(DOWN * 2.3)
        self.play(FadeIn(total))
        self.say("With no dim, every axis folds and one number is left.")
        self.play(FadeOut(VGroup(row_box, call1, sum1, shape1, total)))

        # 4. mean with keepdim, and why it matters.
        keep = TensorGrid(n["mean1_keep"], theme=theme).next_to(grid, RIGHT, buff=1.4)
        keep_call = code("x.mean(dim=1, keepdim=True)", 22).next_to(keep, UP, buff=0.4)
        keep_shape = words(f"shape {_shape(tuple(n['mean1_keep'].shape))}", 22, focus).next_to(
            keep, DOWN, buff=0.3
        )
        self.play(
            VGroup(grid, arrows).animate.shift(LEFT * 2.2),
            FadeOut(line),
        )
        keep.move_to(RIGHT * 2.8 + grid.get_center()[1] * UP)
        keep_call.next_to(keep, UP, buff=0.4)
        keep_shape.next_to(keep, DOWN, buff=0.3)
        self.play(FadeIn(keep_call), FadeIn(keep), FadeIn(keep_shape))
        self.say("keepdim=True keeps the folded axis, with size 1: shape (2, 1).")
        self.say("The means stand as a column, each next to its own row.")
        sub = code("x - x.mean(dim=1, keepdim=True)", 22).move_to(DOWN * 1.0)
        centred = TensorGrid(n["centred"], theme=theme).next_to(sub, DOWN, buff=0.35)
        self.play(FadeIn(sub), FadeIn(centred))
        self.say("So subtracting it centres each row: the (2, 1) column broadcasts across.")
        self.play(FadeOut(VGroup(sub, centred)))

        bad = code("x - x.mean(dim=1)", 22).move_to(DOWN * 1.0)
        error = words("RuntimeError: " + n["mismatch"], 18, theme.error_color).next_to(
            bad, DOWN, buff=0.35
        )
        self.play(FadeIn(bad))
        self.play(FadeIn(error))
        self.say("Without keepdim the means have shape (2,), which lines up with the columns.")
        self.say("Here PyTorch catches it, because 3 columns don't match 2 means.")
        self.play(FadeOut(VGroup(bad, error, grid, arrows, keep, keep_call, keep_shape)))

        # The square-matrix trap.
        sq_line = code("s = torch.arange(9.).reshape(3, 3)").to_edge(UP, buff=1.0)
        sq_wrong = TensorGrid(n["wrong"], theme=theme)
        sq_right = TensorGrid(n["right"], theme=theme)
        pair = VGroup(
            VGroup(code("s - s.mean(dim=1)", 22), sq_wrong).arrange(DOWN, buff=0.3),
            VGroup(code("s - s.mean(dim=1, keepdim=True)", 22), sq_right).arrange(DOWN, buff=0.3),
        ).arrange(RIGHT, buff=1.5)
        pair.move_to(DOWN * 0.1)
        verdicts = VGroup(
            words("no error, wrong", 22, theme.error_color).next_to(pair[0], DOWN, buff=0.3),
            words("each row centred", 22, focus).next_to(pair[1], DOWN, buff=0.3),
        )
        self.play(FadeIn(sq_line))
        self.play(FadeIn(pair))
        self.say("Now a square matrix. Both lines run. Only one is right.")
        self.play(FadeIn(verdicts))
        self.say("Without keepdim, row means were subtracted from columns. No error tells you.")
        self.mark_poster()
        self.play(FadeOut(VGroup(sq_line, pair, verdicts)))

        # 5. max: values and indices.
        scores = n["scores"]
        sc_line = code("scores = torch.tensor([[2., 7., 1.], [8., 3., 5.]])", 22).to_edge(
            UP, buff=1.0
        )
        sc_grid = TensorGrid(scores, theme=theme).move_to(UP * 0.8)
        self.play(FadeIn(sc_line), FadeIn(sc_grid))
        self.say("Scores for 2 samples over 3 classes. Which class wins each row?")
        boxes = VGroup(
            *(
                SurroundingRectangle(sc_grid.cell(i, int(j)).square, color=focus, buff=0.04)
                for i, j in enumerate(n["max_indices"])
            )
        )
        result = VGroup(
            code(f"values  = {listing(n['max_values'])}", 22),
            code(f"indices = {n['max_indices'].tolist()}", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        max_call = code("scores.max(dim=1)", 24)
        VGroup(max_call, result).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(DOWN * 1.3)
        self.play(FadeIn(max_call), Create(boxes))
        self.play(FadeIn(result))
        self.say("max(dim=1) returns two things: the largest value and where it sits.")
        self.say(
            f"argmax(dim=1) is just the indices, {n['max_indices'].tolist()}: "
            "the predicted class of each sample."
        )
        self.play(FadeOut(VGroup(max_call, result, boxes)))

        # 6. Gradients: sum spreads ones, max picks one cell.
        g_max = TensorGrid(n["max_grad"], theme=theme).move_to(DOWN * 1.3)
        g_line = code("scores.amax(dim=1).sum().backward()", 22).next_to(g_max, UP, buff=0.3)
        as_gradient(g_max)
        g_label = words("scores.grad", 22, grad_color).next_to(g_max, LEFT, buff=0.6)
        self.play(FadeIn(g_line))
        self.play(FadeIn(g_max), FadeIn(g_label))
        self.say("Backward through max: only the winning cell gets gradient 1. The rest get 0.")
        g_sum = as_gradient(TensorGrid(n["sum_grad"], theme=theme).move_to(g_max))
        s_line = code("scores.sum(dim=1).sum().backward()", 22).move_to(g_line)
        self.play(ReplacementTransform(g_max, g_sum), ReplacementTransform(g_line, s_line))
        self.say("Backward through sum is the opposite: every input adds in once, so each gets 1.")
        self.play(FadeOut(VGroup(sc_line, sc_grid, s_line, g_sum, g_label)))

        # 7. Variance and its correction.
        row = n["row"]
        var_line = code("r = x[0]  # tensor([1., 2., 3.])", 22).to_edge(UP, buff=1.0)
        formula = words("var = Σ (rᵢ − mean)² ÷ (N − c)", 30, focus).move_to(UP * 1.2)
        steps = VGroup(
            words(f"mean = {fmt(n['row_mean'])}", 24),
            words(
                "squared gaps: "
                + ", ".join(fmt(d) for d in n["deviations"])
                + f"   sum = {fmt(n['dev_sum'])}",
                24,
            ),
            words(
                f"c = 1 (default):  {fmt(n['dev_sum'])} ÷ {len(row) - 1} = {fmt(n['var1'])}",
                24,
            ),
            words(
                f"c = 0:  {fmt(n['dev_sum'])} ÷ {len(row)} = {fmt(n['var0'])}",
                24,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        steps.next_to(formula, DOWN, buff=0.5)
        self.play(FadeIn(var_line))
        self.play(Write(formula), run_time=1.5)
        self.say("Variance is a reduction too: the average squared gap from the mean.")
        self.play(FadeIn(steps[:2]))
        self.say(f"Here the gaps squared add to {fmt(n['dev_sum'])}. Then divide by N − c.")
        self.play(FadeIn(steps[2]))
        self.say("PyTorch divides by N − 1 by default: the unbiased estimate from a sample.")
        self.play(FadeIn(steps[3]))
        self.say(
            "correction=0 divides by N. NumPy's var does this by default, so they can disagree."
        )
        self.play(FadeOut(VGroup(var_line, formula, steps)))

        # 8. Deep learning: per-channel statistics.
        bn = VGroup(
            code(f"batch = torch.randn{_shape(n['batch_shape'])}  # (N, C, H, W)", 22),
            code("m = batch.mean(dim=(0, 2, 3), keepdim=True)", 22),
            words(f"m.shape = {_shape(n['channel_shape'])}", 24, focus),
            code("m.flatten()  # " + listing(n["channel_mean"].flatten()), 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        bn.move_to(UP * 0.5)
        self.play(FadeIn(bn[0]))
        self.say("BatchNorm needs one mean per colour channel, over every image and pixel.")
        self.play(FadeIn(bn[1:3]))
        self.say(
            "Reduce over dims 0, 2 and 3 at once. keepdim leaves (1, 3, 1, 1), "
            "ready to broadcast back."
        )
        self.play(FadeIn(bn[3]))
        self.say("Three numbers, one per channel. batch - m centres every channel.")
        self.play(FadeOut(bn))

        # 9. The summary.
        summary = VGroup(
            words("dim: the axis that disappears", 28),
            words("keepdim=True: keep it with size 1, so it broadcasts back", 28),
            words("max gives values and indices; argmax gives the indices", 28),
            words("var divides by N − 1 unless correction=0", 28, focus),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(summary), run_time=2.5)
        self.say("Name the axis you fold, and keep it when the result goes back in.")
        self.wait(1)
