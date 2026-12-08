"""L.04 Matrix multiplication and batching.

Goal: each entry of A @ B is one row of A dotted with one column of B, so the
inner sizes must match: (m, K) @ (K, n) gives (m, n). As maps, A @ B means
"do B, then A". The order matters, the grouping does not, and it costs
2·m·n·K flops. Leading dimensions are a batch: matmul runs one product per
batch entry and broadcasts the batch dimensions; bmm does not broadcast.

Misunderstanding it corrects: that A * B is the matrix product. ``*``
multiplies matching entries; ``@`` sums a row against a column. A second one:
that A @ B and B @ A are the same.

Steps: the shapes and the inner sizes that cancel; row against column for all
four entries of a 2 x 3 times 3 x 2 product; mm, matmul and @ agree; a shape
that does not match, and PyTorch's error; shear then turn against the single
product, the other order, and * against @; the rules for 1-D arguments; a
batch of products with bmm, bmm refusing to broadcast, and matmul's
broadcasting rule; nn.Linear as addmm and attention scores as a batched
product; the cost 2·m·n·K as a block of cubes, counted by PyTorch, and
multi_dot choosing the cheap grouping of three matrices.

Design choices: the two orders of the maps play in two planes side by side,
so the viewer compares them at a glance instead of from memory. The block of
cubes is a flat drawing of a 3-D block; it shows a count, not distances.

Sources: PyTorch docs for ``torch.matmul`` (the 1-D and broadcasting rules),
``torch.mm``, ``torch.bmm``, ``torch.addmm``, ``torch.baddbmm``,
``torch.linalg.multi_dot``, ``nn.functional.linear`` and
``torch.utils.flop_counter.FlopCounterMode``. Encyclopedia entry L.04.

Render it with:

    manim -qm gallery/l04_matmul.py MatmulFilm
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    ApplyMatrix,
    Arrow,
    Cutout,
    FadeIn,
    FadeOut,
    Indicate,
    Line,
    NumberPlane,
    Polygon,
    Rectangle,
    Square,
    SurroundingRectangle,
    Text,
    Transform,
    VGroup,
    Write,
)
from torch.utils.flop_counter import FlopCounterMode

from _film import Film
from manim_torch import TensorGrid, get_theme
from manim_torch.core.format import fmt

A = [[1.0, 2.0, 0.0], [-1.0, 3.0, 2.0]]
B = [[4.0, 1.0], [-1.0, 0.0], [2.0, 3.0]]
SHEAR = [[1.0, 1.0], [0.0, 1.0]]
TURN = [[0.0, -1.0], [1.0, 0.0]]
X = [1.0, 2.0]
SEED = 0
BATCH_A, BATCH_B = (4, 2, 3), (4, 3, 2)
WIDE_A, WIDE_B = (10, 1, 4, 5), (3, 5, 6)
LINEAR_IN, LINEAR_OUT, EXAMPLES = 784, 128, 32
HEADS = (2, 4, 6, 8)  # batch, heads, tokens, features per head
CHAIN = ((10, 100), (100, 5), (5, 50))


def flops(fn: Any) -> tuple[Any, int]:
    """Run ``fn`` and return its result and the flops PyTorch counted."""
    with FlopCounterMode(display=False) as counter:
        out = fn()
    return out, int(counter.get_total_flops())


def error(fn: Any) -> str:
    """Run ``fn`` and return the message of the RuntimeError it raises."""
    try:
        fn()
    except RuntimeError as e:
        return str(e).splitlines()[0]
    raise AssertionError("expected a RuntimeError")


def mat(t: torch.Tensor) -> str:
    """A small matrix written as nested lists, each number by fmt."""
    return "[" + ", ".join("[" + ", ".join(fmt(v) for v in row) + "]" for row in t.tolist()) + "]"


def times(x: float, y: float) -> str:
    """A product written with a times sign, a negative factor in brackets."""
    right = f"({fmt(y)})" if y < 0 else fmt(y)
    return f"{fmt(x)}×{right}"


def l04_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a, b = torch.tensor(A), torch.tensor(B)
    c, c_flops = flops(lambda: a @ b)
    cells = {
        (i, j): ([(a[i, k].item(), b[k, j].item()) for k in range(a.shape[1])], c[i, j].item())
        for i in range(c.shape[0])
        for j in range(c.shape[1])
    }
    s, r, x = torch.tensor(SHEAR), torch.tensor(TURN), torch.tensor(X)
    v, w = torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 1.0])

    torch.manual_seed(SEED)
    ba, bb = torch.randn(BATCH_A), torch.randn(BATCH_B)
    bc = torch.bmm(ba, bb)
    one_bias = torch.randn(BATCH_A[0], BATCH_A[1], BATCH_B[2])
    wa, wb = torch.randn(WIDE_A), torch.randn(WIDE_B)

    xs = torch.randn(EXAMPLES, LINEAR_IN)
    layer = torch.nn.Linear(LINEAR_IN, LINEAR_OUT)
    with torch.no_grad():
        out = layer(xs)
        fused = torch.addmm(layer.bias, xs, layer.weight.T)
    q, k = torch.randn(HEADS), torch.randn(HEADS)

    p, m, z = (torch.randn(shape) for shape in CHAIN)
    left, left_flops = flops(lambda: (p @ m) @ z)
    right, right_flops = flops(lambda: p @ (m @ z))
    multi, multi_flops = flops(lambda: torch.linalg.multi_dot([p, m, z]))
    return {
        "a": a,
        "b": b,
        "c": c,
        "cells": cells,
        "same": bool(torch.equal(torch.mm(a, b), c) and torch.equal(torch.matmul(a, b), c)),
        "rows_dot_columns": bool(
            all(torch.dot(a[i], b[:, j]) == c[i, j] for (i, j) in cells)  # L.01
        ),
        "mismatch": error(lambda: a @ a),
        "c_flops": c_flops,
        "s": s,
        "r": r,
        "rs": r @ s,
        "sr": s @ r,
        "commute": bool(torch.equal(r @ s, s @ r)),
        "grouping": bool(torch.allclose((r @ s) @ x, r @ (s @ x))),
        "rs_x": (r @ s) @ x,
        "entrywise": s * r,
        "vv": (v @ v),
        "av": a @ v,
        "wa": w @ a,
        "bmm_shape": tuple(bc.shape),
        "bmm_slices": bool(all(torch.allclose(bc[i], ba[i] @ bb[i]) for i in range(BATCH_A[0]))),
        "baddbmm": bool(torch.allclose(torch.baddbmm(one_bias, ba, bb), one_bias + bc)),
        "bmm_error": error(lambda: torch.bmm(ba, bb[:1])),
        "wide_shape": tuple((wa @ wb).shape),
        "linear_shape": tuple(out.shape),
        "addmm": bool(
            torch.allclose(out, fused)
            and torch.allclose(F.linear(xs, layer.weight, layer.bias), fused)
        ),
        "scores_shape": tuple((q @ k.transpose(-2, -1)).shape),
        "left_flops": left_flops,
        "right_flops": right_flops,
        "multi_flops": multi_flops,
        "chain_same": bool(
            torch.allclose(left, right, atol=1e-4) and torch.allclose(left, multi, atol=1e-4)
        ),
    }


class MatmulFilm(Film):
    """The L.04 film: a row meets a column, maps follow maps, and batches run at once."""

    film_id = "l04_matmul"
    title = "L.04  Matrix multiplication and batching"

    def construct(self) -> None:
        """Play the film."""
        self.n = l04_numbers()
        self.theme = get_theme()
        self.promise()
        self.row_meets_column()
        self.maps()
        self.vectors()
        self.batches()
        self.deep_learning()
        self.cost()
        self.summary()

    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def code(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line of code."""
        line = Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)
        if line.width > 12.5:
            line.scale_to_fit_width(12.5)
        return line

    def block(self, *lines: str, size: float = 22) -> VGroup:
        """Lines of code, left-aligned."""
        group = VGroup(*(self.code(line, size) for line in lines))
        return group.arrange(DOWN, aligned_edge=LEFT, buff=0.25)

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("Each entry of A @ B is a row of A dotted with a column of B.", 28),
            self.words("As maps, A @ B means: do B, then A.", 26, self.theme.highlight_color),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We build one product by hand, then follow it as a map, in batches and in cost.")
        self.play(FadeOut(lines))

    # 1. Shapes, then row against column.
    def row_meets_column(self) -> None:
        """Steps 1 and 2: the shapes, then every entry of a 2 x 3 times 3 x 2 product."""
        n, t = self.n, self.theme
        focus = t.highlight_color
        theme = replace(t, cell_size=0.75)
        ga, gb, gc = (TensorGrid(n[key], theme=theme) for key in ("a", "b", "c"))
        for cell in gc.cells:
            cell.label.set_opacity(0)
        gc.move_to(LEFT * 2.8 + DOWN * 1.3)
        gb.next_to(gc, UP, buff=0.55)
        ga.next_to(gc, LEFT, buff=0.55)
        names = VGroup(
            self.words("A", 26).next_to(ga, UP, buff=0.2),
            self.words("B", 26).next_to(gb, LEFT, buff=0.3),
            self.words("C = A @ B", 24).next_to(gc, DOWN, buff=0.2),
        )
        (rows, inner), (_, cols) = n["a"].shape, n["b"].shape
        self.play(FadeIn(ga), FadeIn(gb), FadeIn(names[:2]))
        self.say(f"A has {rows} rows and {inner} columns. B has {inner} rows and {cols} columns.")

        left = f"({rows}, {inner}) @ ({inner}, {cols})"
        shapes = VGroup(self.code(left, 26), self.code(f"→  {tuple(n['c'].shape)}", 26)).arrange(
            RIGHT, buff=0.35
        )
        shapes.move_to(RIGHT * 2.6 + UP * 2.6)
        glyphs = [g for g, _ in zip(shapes[0], left.replace(" ", ""), strict=True)]
        inners = [glyphs[3], glyphs[7]]  # the two inner sizes
        for g in inners:
            g.set_color(focus)
        self.play(FadeIn(shapes[0]))
        self.say(
            f"Write the shapes side by side. The inner sizes, {inner} and {inner}, must match."
        )
        strikes = VGroup(
            *(
                Line(g.get_corner(DOWN + LEFT), g.get_corner(UP + RIGHT), color=focus)
                for g in inners
            )
        )
        self.play(FadeIn(strikes), FadeIn(shapes[1]))
        self.play(FadeIn(gc), FadeIn(names[2]))
        self.say(f"They cancel. The outer sizes are what remain: the result is {rows} by {cols}.")

        # The first entry, slowly: the row turns to lie along the column.
        pairs, total = n["cells"][(0, 0)]
        row = VGroup(*(ga.cell(0, k) for k in range(inner)))
        col = VGroup(*(gb.cell(k, 0) for k in range(inner)))
        boxes = VGroup(
            SurroundingRectangle(row, color=focus), SurroundingRectangle(col, color=focus)
        )
        self.play(FadeIn(boxes))
        self.say("C[0, 0] uses row 0 of A and column 0 of B.")
        left_x, top_y = 0.4, 1.4
        a_copies = VGroup(*(ga.cell(0, k).label.copy() for k in range(inner)))
        b_copies = VGroup(*(gb.cell(k, 0).label.copy() for k in range(inner)))
        slots = [np.array([left_x, top_y - 0.6 * k, 0]) for k in range(inner)]
        self.play(
            *(m.animate.move_to(slots[k]).set_color(focus) for k, m in enumerate(a_copies)),
            *(m.animate.move_to(slots[k] + RIGHT * 1.1) for k, m in enumerate(b_copies)),
            run_time=2,
        )
        self.say("Turn the row so it lies along the column. Now the entries pair up.")
        products = VGroup()
        for k, (x, y) in enumerate(pairs):
            sign = self.code("×", 24).move_to(slots[k] + RIGHT * 0.55)
            result = self.code(f"= {fmt(x * y)}", 24).move_to(
                slots[k] + RIGHT * 2.1, aligned_edge=LEFT
            )
            products.add(VGroup(sign, result))
        self.play(FadeIn(products))
        self.say(f"Multiply each pair: {', '.join(times(x, y) for x, y in pairs)}.")
        rule = Line(
            slots[2] + DOWN * 0.35, slots[2] + DOWN * 0.35 + RIGHT * 3.2, color=t.stroke_color
        )
        sum_text = self.code(f"sum = {fmt(total)}", 26, focus).next_to(rule, DOWN, buff=0.2)
        sum_text.align_to(rule, LEFT)
        self.play(FadeIn(rule), FadeIn(sum_text))
        self.say(f"Add the products: {fmt(total)}. A row times a column is a dot product.")
        target = gc.cell(0, 0)
        flying = sum_text.copy()
        self.play(flying.animate.move_to(target).scale(0.6), run_time=1.2)
        self.remove(flying)
        target.label.set_opacity(1)
        self.play(Indicate(target, color=focus))
        self.mark_poster()
        self.say(f"That number is C[0, 0] = {fmt(total)}.")
        work = VGroup(a_copies, b_copies, products, rule, sum_text)
        self.play(FadeOut(work), FadeOut(boxes))

        # The other three entries, one line each.
        formulas = VGroup()
        for i, j in ((0, 1), (1, 0), (1, 1)):
            pairs, total = n["cells"][(i, j)]
            row = VGroup(*(ga.cell(i, k) for k in range(inner)))
            col = VGroup(*(gb.cell(k, j) for k in range(inner)))
            boxes = VGroup(
                SurroundingRectangle(row, color=focus), SurroundingRectangle(col, color=focus)
            )
            line = self.code(
                f"C[{i}, {j}] = " + " + ".join(times(x, y) for x, y in pairs) + f" = {fmt(total)}",
                22,
            )
            formulas.add(line)
            formulas.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            formulas.move_to(UP * 1.2).align_to(LEFT * 1.3, LEFT)
            self.play(FadeIn(boxes), FadeIn(line))
            gc.cell(i, j).label.set_opacity(1)
            self.play(Indicate(gc.cell(i, j), color=focus))
            self.say(f"Row {i} of A against column {j} of B gives C[{i}, {j}] = {fmt(total)}.")
            self.play(FadeOut(boxes))
        code = self.block(
            f"C = A @ B  # {mat(n['c'])}",
            f"torch.mm(A, B), torch.matmul(A, B)  # equal: {n['same']}",
            f"C[i, j] == torch.dot(A[i], B[:, j])  # {n['rows_dot_columns']}",
            size=20,
        ).next_to(formulas, DOWN, buff=0.5)
        code.align_to(formulas, LEFT)
        self.play(FadeIn(code))
        self.say("In PyTorch, A @ B, torch.matmul and torch.mm all give this C.")
        self.say("Every entry is a dot product, from L.01, of a row of A and a column of B.")

        # The edge case: the inner sizes do not match.
        self.play(FadeOut(formulas), FadeOut(code), FadeOut(shapes), FadeOut(strikes))
        wrong = VGroup(
            self.code(f"A @ A   # {(rows, inner)} @ {(rows, inner)}", 22),
            *(
                self.code(line, 18, t.error_color)
                for line in textwrap.wrap(f"RuntimeError: {n['mismatch']}", 48)
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        wrong.move_to(UP * 1.4).align_to(LEFT * 1.3, LEFT)
        self.play(FadeIn(wrong[0]))
        self.say(f"Try A @ A. A row of A has {inner} numbers; a column of A has only {rows}.")
        self.play(FadeIn(wrong[1:]))
        self.say("The pairs can't line up, so PyTorch refuses and names both shapes.")
        self.play(FadeOut(VGroup(ga, gb, gc, names, wrong)))

    # 2. Products as maps.
    def maps(self) -> None:
        """Steps 3 and 4: S then R against R @ S; the other order; * against @."""
        n, t = self.n, self.theme
        unit = 4.4 / 6

        def plane(center: np.ndarray) -> NumberPlane:
            return NumberPlane(
                x_range=(-3, 3, 1),
                y_range=(-3, 3, 1),
                x_length=4.4,
                y_length=4.4,
                background_line_style={"stroke_opacity": 0.5},
            ).move_to(center)

        def arrows(center: np.ndarray, m: torch.Tensor) -> VGroup:
            ends = m.T.tolist()  # the columns: where î and ĵ land
            colors = (t.i_hat_color, t.j_hat_color)
            return VGroup(
                *(
                    Arrow(center, center + unit * np.array([e[0], e[1], 0]), buff=0, color=c)
                    for e, c in zip(ends, colors, strict=True)
                )
            )

        def move(
            p: NumberPlane,
            arr: VGroup,
            center: np.ndarray,
            m: torch.Tensor,
            total: torch.Tensor,
            arc: float = 0.0,
        ) -> None:
            self.play(
                ApplyMatrix(m.numpy(), p, about_point=center, path_arc=arc),
                Transform(arr, arrows(center, total), path_arc=arc),
                run_time=2,
            )

        eye = torch.eye(2)
        lc, rc = LEFT * 3.4 + DOWN * 0.4, RIGHT * 3.4 + DOWN * 0.4
        lp, rp = plane(lc), plane(rc)
        la, ra = arrows(lc, eye), arrows(rc, eye)
        lt = self.words("S, then R", 26).next_to(lp, UP, buff=0.25)
        rt = self.words("R @ S, once", 26).next_to(rp, UP, buff=0.25)
        # Grid lines that leave a panel are hidden behind a mask with two windows.
        frame = Rectangle(width=16, height=9.5)
        windows = [Square(4.4).move_to(c) for c in (lc, rc)]
        mask = Cutout(
            frame, *windows, fill_color=t.background_color, fill_opacity=1, stroke_width=0
        )
        mask.set_z_index(5)
        borders = VGroup(*(w.set_stroke(t.stroke_color, 1.5) for w in windows)).set_z_index(6)
        for label in (lt, rt):
            label.set_z_index(7)
        self.add(mask)
        self.play(FadeIn(lp), FadeIn(rp), FadeIn(la), FadeIn(ra), FadeIn(borders))
        self.say("Now the same product as moves of the plane. Each matrix is a map, as in L.03.")
        self.play(FadeIn(lt))
        move(lp, la, lc, n["s"], n["s"])
        self.say(f"S is a shear, {mat(n['s'])}. It slides the plane sideways.")
        move(lp, la, lc, n["r"], n["rs"], math.pi / 2)
        self.say(f"Then R, {mat(n['r'])}, turns it a quarter turn.")
        self.play(FadeIn(rt))
        move(rp, ra, rc, n["rs"], n["rs"])
        self.say(f"On the right, one matrix: R @ S = {mat(n['rs'])}.")
        self.say("Same grid, same arrows. R @ S means: do S first, then R.")
        self.say("The columns of R @ S are where î and ĵ end up after both moves.")

        # The other order.
        new_rp, new_ra = plane(rc), arrows(rc, eye)
        new_rt = self.words("S @ R: R first, then S", 26, t.error_color).next_to(
            new_rp, UP, buff=0.25
        )
        new_rt.set_z_index(7)
        self.play(FadeOut(rp), FadeOut(ra), FadeOut(rt))
        self.play(FadeIn(new_rp), FadeIn(new_ra), FadeIn(new_rt))
        move(new_rp, new_ra, rc, n["sr"], n["sr"])
        self.say(f"Swap the order: S @ R = {mat(n['sr'])}. A different grid.")
        self.say("Turn then shear is not shear then turn. In general A @ B ≠ B @ A.")
        self.play(FadeOut(VGroup(lp, la, lt, new_rp, new_ra, new_rt, borders)))
        self.remove(mask)

        rows = self.block(
            f"R @ S  # {mat(n['rs'])}",
            f"S @ R  # {mat(n['sr'])}",
            f"torch.equal(R @ S, S @ R)  # {n['commute']}",
            f"torch.allclose((R @ S) @ x, R @ (S @ x))  # {n['grouping']}",
            f"S * R  # {mat(n['entrywise'])}",
            size=24,
        ).move_to(UP * 0.5)
        self.play(FadeIn(rows[:3]))
        self.say("In code: the two orders give different matrices.")
        self.play(FadeIn(rows[3]))
        self.say("The grouping does not matter, though. (R @ S) @ x equals R @ (S @ x).")
        self.play(FadeIn(rows[4]))
        rows[4].set_color(t.error_color)
        self.say("And * is not the matrix product. It multiplies matching entries, one by one.")
        self.say("S * R is not a move of the plane made of two moves. Use @ for that.")
        self.play(FadeOut(rows))

    # 3. Vectors.
    def vectors(self) -> None:
        """Matmul's rules for 1-D arguments."""
        n = self.n
        rows = self.block(
            "v = torch.tensor([1., 2., 3.])",
            f"v @ v  # {fmt(n['vv'])}, shape ()",
            f"A @ v  # [{', '.join(fmt(x) for x in n['av'])}], shape {tuple(n['av'].shape)}",
            "w = torch.tensor([1., 1.])",
            f"w @ A  # [{', '.join(fmt(x) for x in n['wa'])}], shape {tuple(n['wa'].shape)}",
            size=24,
        ).move_to(UP * 0.6)
        self.play(FadeIn(rows[:2]))
        self.say("matmul also takes 1-D tensors. Two vectors give their dot product, a 0-d tensor.")
        self.play(FadeIn(rows[2]))
        self.say("A @ v treats v as a column, multiplies, then drops that extra axis.")
        self.play(FadeIn(rows[3:]))
        self.say(
            f"w @ A treats w as a row. The result is a vector, not a 1 by {n['wa'].numel()} matrix."
        )
        self.play(FadeOut(rows))

    # 4. Batches.
    def batches(self) -> None:
        """Step 5: a stack of products, bmm, and matmul's broadcasting rule."""
        n, t = self.n, self.theme
        torch.manual_seed(SEED)
        grids = [
            TensorGrid(torch.zeros(shape), show_values=False, theme=replace(t, cell_size=0.5))
            for shape in (BATCH_A, BATCH_B, n["bmm_shape"])
        ]
        ops = [self.code("@", 30), self.code("=", 30)]
        row = VGroup(grids[0], ops[0], grids[1], ops[1], grids[2]).arrange(RIGHT, buff=0.6)
        row.move_to(UP * 1.9)
        labels = VGroup(
            *(
                self.code(str(shape), 20).next_to(g, DOWN, buff=0.25)
                for g, shape in zip(grids, (BATCH_A, BATCH_B, n["bmm_shape"]), strict=True)
            )
        )
        self.play(FadeIn(row), FadeIn(labels))
        self.say(
            f"A batch: {BATCH_A[0]} matrices of shape {BATCH_A[1:]}, "
            f"and {BATCH_B[0]} of shape {BATCH_B[1:]}."
        )
        for k in range(BATCH_A[0]):
            layer = [VGroup(*(c for c in g.cells if c.index[0] == k)) for g in grids]
            self.play(*(Indicate(m, color=t.highlight_color) for m in layer), run_time=0.7)
        self.say("Layer k of the output is layer k of A times layer k of B. All run in one call.")
        code = self.block(
            f"torch.bmm(A, B).shape  # {n['bmm_shape']}",
            f"out[k] matches A[k] @ B[k], every k  # {n['bmm_slices']}",
            f"torch.baddbmm(C, A, B) == C + torch.bmm(A, B)  # {n['baddbmm']}",
            size=20,
        ).next_to(labels, DOWN, buff=0.45)
        self.play(FadeIn(code[:2]))
        self.say("torch.bmm is the batched mm. Each slice matches a single product.")
        self.play(FadeIn(code[2]))
        self.say("baddbmm adds a tensor to the batched product in the same call.")
        refuse = VGroup(
            self.code(f"torch.bmm(A, B[:1])  # {BATCH_A} and {(1, *BATCH_B[1:])}", 20),
            *(
                self.code(line, 18, t.error_color)
                for line in textwrap.wrap(f"RuntimeError: {n['bmm_error']}", 64)
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        refuse.next_to(code, DOWN, buff=0.35).align_to(code, LEFT)
        self.play(FadeIn(refuse))
        self.say("bmm wants both batches the same size. It never broadcasts.")
        self.play(FadeOut(VGroup(row, labels, code, refuse)))

        # matmul broadcasts the batch dimensions.
        table = [
            ("A", WIDE_A[:-2], WIDE_A[-2:]),
            ("B", WIDE_B[:-2], WIDE_B[-2:]),
            ("A @ B", n["wide_shape"][:-2], n["wide_shape"][-2:]),
        ]
        names = VGroup(*(self.code(name, 26) for name, _, _ in table))
        batch = VGroup(*(self.code(", ".join(map(str, b)), 26) for _, b, _ in table))
        mats = VGroup(
            *(self.code(", ".join(map(str, m)), 26, t.highlight_color) for _, _, m in table)
        )
        names.arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to(LEFT * 3.8 + UP * 0.9)
        for b, m, name in zip(batch, mats, names, strict=True):
            b.match_y(name).align_to(LEFT * 0.4, RIGHT)
            m.match_y(name).align_to(RIGHT * 0.6, LEFT)
        heads = VGroup(
            self.words("batch dims", 22).next_to(batch, UP, buff=0.35).align_to(batch, RIGHT),
            self.words("matrix dims", 22, t.highlight_color)
            .next_to(mats, UP, buff=0.35)
            .align_to(mats, LEFT),
        )
        self.play(FadeIn(names[:2]), FadeIn(batch[:2]), FadeIn(mats[:2]), FadeIn(heads))
        self.say("torch.matmul splits each shape: the last two dims are the matrices.")
        self.say("Everything before them is batch, and the batch dims broadcast, as in T.08.")
        self.play(FadeIn(names[2]), FadeIn(batch[2]), FadeIn(mats[2]))
        out = n["wide_shape"]
        self.say(
            f"Batch {WIDE_A[:-2]} with {WIDE_B[:-2]} gives {out[:-2]}. "
            f"Matrices {WIDE_A[-2:]} @ {WIDE_B[-2:]} give {out[-2:]}."
        )
        self.say(f"So the result has shape {out}: {math.prod(out[:-2])} products in one call.")
        self.play(FadeOut(VGroup(names, batch, mats, heads)))

    # 5. Where it is used.
    def deep_learning(self) -> None:
        """nn.Linear on a batch, and attention scores."""
        n = self.n
        linear = self.block(
            f"x = torch.randn({EXAMPLES}, {LINEAR_IN})",
            f"layer = nn.Linear({LINEAR_IN}, {LINEAR_OUT})",
            f"layer(x).shape  # {n['linear_shape']}",
            f"layer(x) == torch.addmm(layer.bias, x, layer.weight.T)  # {n['addmm']}",
            size=22,
        )
        attention = self.block(
            f"q = torch.randn{HEADS};  k = torch.randn{HEADS}",
            f"(q @ k.transpose(-2, -1)).shape  # {n['scores_shape']}",
            size=22,
        )
        VGroup(linear, attention).arrange(DOWN, aligned_edge=LEFT, buff=0.7).move_to(UP * 0.5)
        self.play(FadeIn(linear[:3]))
        self.say(f"nn.Linear on a batch of {EXAMPLES} examples is one matrix product.")
        self.play(FadeIn(linear[3]))
        self.say("addmm adds the bias in the same call: x @ Wᵀ + b. That is what F.linear runs.")
        self.play(FadeIn(attention))
        self.say(
            f"Attention scores: batch {HEADS[0]} and {HEADS[1]} heads, so {HEADS[0] * HEADS[1]} "
            f"products of ({HEADS[2]}, {HEADS[3]}) @ ({HEADS[3]}, {HEADS[2]})."
        )
        self.say("Most of the work in a network is matrix products like these.")
        self.play(FadeOut(VGroup(linear, attention)))

    # 6. Cost.
    def cubes(
        self, m: int, k: int, n: int, size: float
    ) -> tuple[VGroup, dict[tuple[int, int, int], VGroup]]:
        """A flat drawing of an m x k x n block of unit cubes, back to front."""
        t = self.theme
        dx, dy = 0.45 * size, 0.35 * size
        found: dict[tuple[int, int, int], VGroup] = {}
        group = VGroup()
        for depth in reversed(range(k)):
            for i in reversed(range(m)):
                for j in range(n):
                    o = np.array([j * size + depth * dx, -i * size + depth * dy, 0])
                    s, d = size, np.array([dx, dy, 0])
                    corners = [o, o + RIGHT * s, o + RIGHT * s + UP * s, o + UP * s]
                    style = {
                        "color": t.text_color,
                        "stroke_width": 1.5,
                        "fill_color": t.float_color,
                    }
                    front = Polygon(*corners, fill_opacity=0.55, **style)
                    top = Polygon(
                        corners[3],
                        corners[2],
                        corners[2] + d,
                        corners[3] + d,
                        fill_opacity=0.35,
                        **style,
                    )
                    side = Polygon(
                        corners[1],
                        corners[1] + d,
                        corners[2] + d,
                        corners[2],
                        fill_opacity=0.25,
                        **style,
                    )
                    cube = VGroup(side, top, front)
                    found[(i, depth, j)] = cube
                    group.add(cube)
        return group, found

    def cost(self) -> None:
        """Step 6: 2·m·n·K flops as a block, and multi_dot's grouping."""
        n, t = self.n, self.theme
        focus = t.highlight_color
        m, k, w = n["a"].shape[0], n["a"].shape[1], n["b"].shape[1]
        block, cubes = self.cubes(m, k, w, 0.9)
        block.move_to(LEFT * 3.2 + UP * 0.4)
        dims = VGroup(
            self.words(f"m = {m} rows", 22).next_to(block, LEFT, buff=0.3),
            self.words(f"n = {w} columns", 22).next_to(block, DOWN, buff=0.3),
            self.words(f"K = {k} deep", 22).next_to(block, UP, buff=0.3),
        )
        self.play(FadeIn(block, lag_ratio=0.05), FadeIn(dims), run_time=2)
        self.say("Stack one cube for every multiply: m rows, n columns, K deep.")
        one = VGroup(*(cubes[(0, d, 0)] for d in range(k)))
        self.play(one.animate.set_fill(focus, opacity=0.8))
        self.say(f"One output entry is one row of cubes going in: {k} multiplies and their adds.")
        counts = VGroup(
            self.words(f"{m} × {w} × {k} = {m * w * k} multiply-adds", 26),
            self.words(f"× 2 = {2 * m * w * k} flops", 26),
            self.code(f"FlopCounterMode: {n['c_flops']}", 24, focus),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        counts.move_to(RIGHT * 3.3 + UP * 0.6)
        self.play(FadeIn(counts[:2]))
        self.say("The volume of the block is the work: 2·m·n·K flops, a multiply and an add each.")
        self.play(FadeIn(counts[2]))
        self.say(f"PyTorch's FlopCounterMode counts the same {n['c_flops']} for A @ B.")
        self.play(FadeOut(VGroup(block, dims, counts)))

        (p0, p1), (_, m1), (_, z1) = CHAIN
        table = self.block(
            f"x {CHAIN[0]}, y {CHAIN[1]}, z {CHAIN[2]}",
            f"(x @ y) @ z  # {n['left_flops']} flops",
            f"x @ (y @ z)  # {n['right_flops']} flops",
            f"torch.linalg.multi_dot([x, y, z])  # {n['multi_flops']} flops",
            f"all three allclose  # {n['chain_same']}",
            size=24,
        ).move_to(UP * 0.5)
        self.play(FadeIn(table[0]))
        self.say("Three matrices. The grouping doesn't change the answer, but it changes the cost.")
        self.play(FadeIn(table[1:3]))
        self.say(
            f"x @ y first makes a small ({p0}, {m1}) matrix. "
            f"y @ z first makes a big ({p1}, {z1}) one."
        )
        self.say(
            f"{n['left_flops']} flops against {n['right_flops']}: "
            f"{fmt(n['right_flops'] / n['left_flops'])} times the work."
        )
        self.play(FadeIn(table[3:]))
        self.say("linalg.multi_dot looks at the shapes and picks the cheap grouping for you.")
        self.play(FadeOut(table))

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("(m, K) @ (K, n) → (m, n): the inner sizes must match", 26),
            self.words("C[i, j] = row i of A · column j of B", 26),
            self.words("A @ B: do B, then A. Order matters; grouping doesn't", 26),
            self.words("leading dims are a batch; matmul broadcasts them, bmm doesn't", 26),
            self.words(
                "@ is the matrix product; * multiplies entry by entry",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Layers, attention and most of a network's work run on this one operation.")
        self.wait(1)
