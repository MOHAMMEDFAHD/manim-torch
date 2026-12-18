"""L.09 Linear systems and the inverse.

Goal: Ax = b can be read two ways. In the row picture each equation is a
line and x is where they cross. In the column picture x holds the weights
that mix the columns of A into b. The inverse undoes A, sending b back to x,
but to compute x you should call torch.linalg.solve, not inv(A) @ b.

Misunderstanding it corrects: that solve(A, b) and inv(A) @ b are the same
computation, so either will do. solve factorises A once and substitutes; it
is cheaper and more accurate. On the 10 x 10 Hilbert matrix, inv(A) @ b
leaves a residual about 1e11 times larger than solve does.

Steps: two lines crossing at (0.8, 1.4); the same answer as weights on the
columns, built up with two sliders; the grid moved by A and moved back by
A⁻¹; inv against solve on the Hilbert matrix; two nearly parallel lines,
where moving b by 0.01 moves x from (1, 1) to (0, 2); a singular matrix,
where solve raises and solve_ex reports instead; batched and triangular
solves; ridge regression as one solve.

Design choices: equation 1 is blue, equation 2 white, and the answer
yellow, in both pictures. In the column picture a1 is blue and a2 white.
Errors are vermilion.

Sources: PyTorch docs for ``torch.linalg.solve``, ``torch.linalg.solve_ex``,
``torch.linalg.inv`` and ``torch.linalg.solve_triangular``; Strang,
Introduction to Linear Algebra, chapter 2; Higham, Accuracy and Stability
of Numerical Algorithms, chapter 14. Encyclopedia entry L.09.

Render it with:

    manim -qm gallery/l09_solve.py SolveFilm
"""

from __future__ import annotations

import textwrap
from typing import Any

import numpy as np
import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    ApplyMatrix,
    Arrow,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    NumberPlane,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

A_VALUES = [[2.0, 1.0], [1.0, 3.0]]
B_VALUES = [3.0, 5.0]
NEAR = [[1.0, 1.0], [1.0, 1.01]]
NEAR_B = [2.0, 2.01]
NUDGE = 0.01
HILBERT = 10
SEED = 0


def l09_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(A_VALUES, dtype=torch.float64)
    b = torch.tensor(B_VALUES, dtype=torch.float64)
    x = torch.linalg.solve(a, b)
    a_inv = torch.linalg.inv(a)

    n = HILBERT
    h = 1 / (torch.arange(n)[:, None] + torch.arange(n)[None, :] + 1.0).double()
    truth = torch.ones(n, dtype=torch.float64)
    hb = h @ truth
    by_solve = torch.linalg.solve(h, hb)
    by_inv = torch.linalg.inv(h) @ hb

    near = torch.tensor(NEAR, dtype=torch.float64)
    near_b = torch.tensor(NEAR_B, dtype=torch.float64)
    moved_b = near_b + torch.tensor([0.0, NUDGE], dtype=torch.float64)

    singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
    try:
        torch.linalg.solve(singular, torch.ones(2))
        solve_error = ""
    except RuntimeError as e:
        solve_error = str(e)
    info = int(torch.linalg.solve_ex(singular, torch.ones(2)).info)

    g = torch.Generator().manual_seed(SEED)
    batch = torch.randn(1000, 3, 3, generator=g) + 3 * torch.eye(3)
    rhs = torch.randn(1000, 3, generator=g)
    batched = torch.linalg.solve(batch, rhs)
    # A float32 solve is exact up to rounding relative to the sizes of A and x.
    # A fixed atol fails on whichever of the 1000 random systems is worst
    # conditioned on a given CPU, so the check scales with each system.
    residual = (torch.einsum("nij,nj->ni", batch, batched) - rhs).norm(dim=1)
    scale = torch.linalg.matrix_norm(batch) * batched.norm(dim=1) + rhs.norm(dim=1)
    batched_ok = bool((residual <= 1e-5 * scale).all())
    upper = torch.tensor([[2.0, 1.0, 1.0], [0.0, 3.0, 1.0], [0.0, 0.0, 4.0]])
    tri = torch.linalg.solve_triangular(upper, torch.full((3, 1), 4.0), upper=True).squeeze()

    features = torch.randn(200, 5, generator=g, dtype=torch.float64)
    true_w = torch.tensor([1.0, -2.0, 0.5, 0.0, 3.0], dtype=torch.float64)
    target = features @ true_w + 0.1 * torch.randn(200, generator=g, dtype=torch.float64)
    ridge = torch.linalg.solve(
        features.T @ features + 0.1 * torch.eye(5, dtype=torch.float64), features.T @ target
    )
    return {
        "a": a,
        "b": b.tolist(),
        "x": x.tolist(),
        "a_inv": a_inv,
        "inverse_ok": bool(torch.allclose(a_inv @ a, torch.eye(2, dtype=torch.float64))),
        "inv_b": (a_inv @ b).tolist(),
        "hilbert_cond": torch.linalg.cond(h).item(),
        "residual_solve": (h @ by_solve - hb).norm().item(),
        "residual_inv": (h @ by_inv - hb).norm().item(),
        "error_solve": (by_solve - truth).norm().item(),
        "error_inv": (by_inv - truth).norm().item(),
        # Rounded to 10 decimals: the exact answers are (1, 1) and (0, 2), and
        # 1.01 is not exact in binary, so the solve leaves 1e-14 dust.
        "near_x": (torch.linalg.solve(near, near_b).round(decimals=10) + 0.0).tolist(),
        "moved_x": (torch.linalg.solve(near, moved_b).round(decimals=10) + 0.0).tolist(),
        "near_cond": torch.linalg.cond(near).item(),
        "solve_error": solve_error,
        "solve_ex_info": info,
        "batched_shape": tuple(batched.shape),
        "batched_ok": batched_ok,
        "triangular": tri.tolist(),
        "ridge": ridge.tolist(),
        "true_w": true_w.tolist(),
    }


def vec(values: list[float]) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in values) + ")"


class SolveFilm(Film):
    """The L.09 film: rows crossing, columns mixing, and solve over inv."""

    film_id = "l09_solve"
    title = "L.09  Linear systems and the inverse"

    def construct(self) -> None:
        """Play the film."""
        self.n = l09_numbers()
        self.theme = get_theme()
        self.promise()
        self.rows()
        self.columns()
        self.inverse()
        self.solve_not_inv()
        self.nearly_parallel()
        self.singular()
        self.code_beat()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def plane(
        self, x_range: tuple[float, float], y_range: tuple[float, float], unit: float, center: Any
    ) -> NumberPlane:
        """A grid with the given ranges, centred at center."""
        t = self.theme
        return NumberPlane(
            x_range=[x_range[0], x_range[1], 1],
            y_range=[y_range[0], y_range[1], 1],
            x_length=(x_range[1] - x_range[0]) * unit,
            y_length=(y_range[1] - y_range[0]) * unit,
            background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.22},
            axis_config={"stroke_color": t.stroke_color, "stroke_opacity": 0.55},
        ).move_to(center)

    def equation_line(
        self,
        plane: NumberPlane,
        p: float,
        q: float,
        r: float,
        color: str,
        width: float = 5,
    ) -> Line:
        """The line p·x + q·y = r, clipped to the plane."""
        x0, x1 = plane.x_range[0], plane.x_range[1]
        y0, y1 = plane.y_range[0], plane.y_range[1]
        ends = []
        for x in (x0, x1):
            ends.append((x, (r - p * x) / q))
        if p:
            for y in (y0, y1):
                ends.append(((r - q * y) / p, y))
        inside = sorted(
            {(round(x, 9), round(y, 9)) for x, y in ends if x0 <= x <= x1 and y0 <= y <= y1}
        )
        start, end = inside[0], inside[-1]
        return Line(plane.c2p(*start), plane.c2p(*end), color=color, stroke_width=width)

    def term(self, coeff: float, name: str) -> str:
        """2x, x or 1.01y: a coefficient of 1 is left out."""
        return name if coeff == 1 else f"{fmt(coeff)}{name}"

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("Ax = b: two pictures of the same answer.", 30),
            self.words(
                "Then why you should solve, and almost never invert.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Solving a linear system is the most common thing linear algebra does.")
        self.play(FadeOut(lines))

    # 1. Rows.
    def rows(self) -> None:
        """Storyboard 1: two lines and their crossing."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        (p1, q1), (p2, q2) = A_VALUES
        r1, r2 = B_VALUES
        plane = self.plane((-1, 3.5), (-1, 3), 1.1, LEFT * 3.2 + DOWN * 0.3)
        eqs = (
            VGroup(
                self.mono(f"{self.term(p1, 'x')} + {self.term(q1, 'y')} = {fmt(r1)}", 26, blue),
                self.mono(f"{self.term(p2, 'x')} + {self.term(q2, 'y')} = {fmt(r2)}", 26),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(RIGHT * 3.6 + UP * 1.7)
        )
        self.play(Create(plane), FadeIn(eqs))
        self.say("Two equations, two unknowns.")
        line1 = self.equation_line(plane, p1, q1, r1, blue)
        line2 = self.equation_line(plane, p2, q2, r2, t.text_color)
        self.play(Create(line1))
        self.say("The row picture: every point on the blue line solves the first equation.")
        self.play(Create(line2))
        self.say("Every point on the white line solves the second.")
        x = n["x"]
        dot = Dot(plane.c2p(*x), color=yellow, radius=0.1)
        label = self.mono(f"x = {vec(x)}", 24, yellow).next_to(dot, RIGHT + UP, buff=0.1)
        self.play(FadeIn(dot), FadeIn(label))
        self.say(f"Only one point is on both: where they cross, x = {vec(x)}.")
        matrix = (
            VGroup(
                BracketMatrix(n["a"], font_size=24),
                self.mono("x =", 24),
                BracketMatrix(torch.tensor(n["b"]), font_size=24),
            )
            .arrange(RIGHT, buff=0.25)
            .move_to(RIGHT * 3.6 + DOWN * 0.4)
        )
        self.play(FadeIn(matrix))
        self.say("Stack the numbers and it is A x = b.")
        self.say("torch.linalg.solve(A, b) returns that crossing point.")
        self.clear()

    # 2. Columns.
    def columns(self) -> None:
        """Storyboard 2: x as the weights on the columns of A."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        plane = self.plane((-1, 4.5), (-1, 5.5), 0.8, LEFT * 3.0 + DOWN * 0.25)
        origin = plane.c2p(0, 0)
        a1 = np.array([A_VALUES[0][0], A_VALUES[1][0]])
        a2 = np.array([A_VALUES[0][1], A_VALUES[1][1]])
        b = np.array(n["b"])
        self.play(Create(plane))
        cols = VGroup(
            Arrow(origin, plane.c2p(*a1), buff=0, color=blue, stroke_width=4, stroke_opacity=0.5),
            Arrow(
                origin,
                plane.c2p(*a2),
                buff=0,
                color=t.text_color,
                stroke_width=4,
                stroke_opacity=0.5,
            ),
        )
        tags = VGroup(
            self.mono("a1", 22, blue).next_to(plane.c2p(*a1), DOWN + RIGHT, buff=0.05),
            self.mono("a2", 22).next_to(plane.c2p(*a2), LEFT, buff=0.1),
        )
        target = Dot(plane.c2p(*b), color=yellow, radius=0.1)
        b_tag = self.mono(f"b = {vec(n['b'])}", 22, yellow).next_to(target, RIGHT, buff=0.15)
        self.play(Create(cols), FadeIn(tags), FadeIn(target), FadeIn(b_tag))
        self.say("The column picture: the columns of A are two arrows, a1 and a2.")
        self.say("The question becomes: how much of each do we need to reach b?")

        w1, w2 = ValueTracker(0.0), ValueTracker(0.0)

        def first() -> Arrow:
            tip = w1.get_value() * a1
            return Arrow(
                origin,
                plane.c2p(*tip),
                buff=0,
                color=blue,
                stroke_width=7,
                max_tip_length_to_length_ratio=0.2,
            )

        def second() -> Arrow:
            start = w1.get_value() * a1
            tip = start + w2.get_value() * a2
            return Arrow(
                plane.c2p(*start),
                plane.c2p(*tip),
                buff=0,
                color=t.text_color,
                stroke_width=7,
                max_tip_length_to_length_ratio=0.2,
            )

        def readout() -> VGroup:
            return (
                VGroup(
                    self.mono(f"x1 = {w1.get_value():.2f}", 26, blue),
                    self.mono(f"x2 = {w2.get_value():.2f}", 26),
                )
                .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
                .move_to(RIGHT * 3.8 + UP * 1.2)
            )

        arrows = always_redraw(lambda: VGroup(first(), second()))
        sliders = always_redraw(readout)
        self.add(arrows, sliders)
        x1, x2 = n["x"]
        self.play(w1.animate.set_value(x1), run_time=2)
        self.say(f"Take {fmt(x1)} of a1.")
        self.play(w2.animate.set_value(x2), run_time=2)
        self.say(f"Then add {fmt(x2)} of a2, starting from the tip. We land exactly on b.")
        same = self.mono("same x as the crossing point", 22, yellow).next_to(
            sliders, DOWN, buff=0.5
        )
        self.play(FadeIn(same))
        self.say("The weights are the same x: rows cross where columns mix to b.")
        self.mark_poster()
        self.clear()

    # 3. The inverse.
    def inverse(self) -> None:
        """Storyboard 3: A moves the grid, A⁻¹ moves it back."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        plane = self.plane((-3, 3), (-1, 5), 0.75, LEFT * 3.2 + DOWN * 0.2)
        center = plane.c2p(0, 0)
        grid = self.plane((-3, 3), (-3, 3), 0.75, center)
        x = n["x"]
        arrow = Arrow(center, plane.c2p(*x), buff=0, color=yellow, stroke_width=6)
        self.play(Create(plane), FadeIn(grid), Create(arrow))
        card = (
            VGroup(
                VGroup(self.mono("A⁻¹ =", 24), BracketMatrix(n["a_inv"], font_size=24)).arrange(
                    RIGHT, buff=0.2
                ),
                self.mono(f"A⁻¹ @ A = I: {n['inverse_ok']}", 22),
                self.mono(f"A⁻¹ @ b = {vec(n['inv_b'])}", 22, yellow),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.35)
            .move_to(RIGHT * 3.6 + UP * 0.6)
        )
        self.say(f"The yellow arrow is x = {vec(x)}.")
        self.play(ApplyMatrix(n["a"].numpy(), VGroup(grid, arrow), about_point=center), run_time=2)
        self.say(f"A moves the whole grid, and carries x to b = {vec(n['b'])}.")
        self.play(FadeIn(card[0]))
        self.play(
            ApplyMatrix(n["a_inv"].numpy(), VGroup(grid, arrow), about_point=center), run_time=2
        )
        self.say("A⁻¹ moves everything back. The grid is square again, and b is back at x.")
        self.play(FadeIn(card[1:]))
        self.say("So x = A⁻¹ b. It exists exactly when det A is not zero (L.08).")
        self.clear()

    def solve_not_inv(self) -> None:
        """The misconception: inv(A) @ b is not the same computation as solve."""
        n, t = self.n, self.theme

        def line(call: str, residual: float, error: float) -> str:
            return f"x = {call}   residual {fmt(residual)}   error {fmt(error)}"

        rows = CodeLines(
            f"A = 10 x 10 Hilbert matrix, κ = {fmt(n['hilbert_cond'])},  true x = all ones",
            line("torch.linalg.solve(A, b)", n["residual_solve"], n["error_solve"]),
            line("torch.linalg.inv(A) @ b ", n["residual_inv"], n["error_inv"]),
            colors={1: t.highlight_color, 2: t.error_color},
            font_size=19,
            line_gap=0.4,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(
            "A common belief: solve(A, b) and inv(A) @ b are the same thing, so either will do."
        )
        self.say("solve factorises A once and substitutes. It never builds the inverse.")
        self.play(FadeIn(rows[2]))
        ratio = n["residual_inv"] / n["residual_solve"]
        self.say("On a badly conditioned matrix, the difference is huge.")
        self.say(f"inv(A) @ b leaves a residual {fmt(ratio)} times larger.")
        self.say(
            "It is also slower. Reach for solve; build an inverse only when you need its entries."
        )
        self.clear()

    # 4. Nearly parallel.
    def nearly_parallel(self) -> None:
        """Storyboard 4: a tiny change in b, a big jump in x."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        (p1, q1), (p2, q2) = NEAR
        r1, r2 = NEAR_B
        plane = self.plane((-1, 3), (-0.5, 3), 1.2, LEFT * 3.0 + DOWN * 0.3)
        shift = ValueTracker(0.0)
        near = torch.tensor(NEAR, dtype=torch.float64)

        def crossing() -> list[float]:
            rhs = torch.tensor([r1, r2 + shift.get_value()], dtype=torch.float64)
            return torch.linalg.solve(near, rhs).tolist()

        line1 = self.equation_line(plane, p1, q1, r1, blue, width=4).set_z_index(2)
        line2 = always_redraw(
            lambda: self.equation_line(
                plane, p2, q2, r2 + shift.get_value(), t.text_color, width=11
            )
        )
        dot = always_redraw(
            lambda: Dot(plane.c2p(*crossing()), color=yellow, radius=0.1).set_z_index(3)
        )
        eqs = (
            VGroup(
                self.mono(f"x + y = {fmt(r1)}", 24, blue),
                self.mono(f"x + {fmt(q2)}y = {fmt(r2)}", 24),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(RIGHT * 3.6 + UP * 1.7)
        )
        self.play(Create(plane), FadeIn(eqs))
        self.play(Create(line1))
        self.add(line2, dot)
        self.say("Two lines that are almost parallel: the thin blue one runs inside the white one.")
        before = self.mono(f"x = {vec(n['near_x'])}", 24, yellow).move_to(RIGHT * 3.6 + UP * 0.3)
        self.play(FadeIn(before))
        self.say(f"They still cross at exactly one point: {vec(n['near_x'])}.")
        moved = self.mono(f"x + {fmt(q2)}y = {fmt(r2 + NUDGE)}", 24).move_to(
            eqs[1], aligned_edge=LEFT
        )
        after = self.mono(f"x = {vec(n['moved_x'])}", 24, t.error_color).next_to(
            before, DOWN, buff=0.3
        )
        self.play(shift.animate.set_value(NUDGE), eqs[1].animate.become(moved), run_time=2.5)
        self.play(FadeIn(after))
        self.say(f"Change one number in b by {fmt(NUDGE)}: the line barely moves.")
        self.say("But the crossing slides far away.")
        self.say(f"x jumps from {vec(n['near_x'])} to {vec(n['moved_x'])}.")
        self.say(f"κ here is {fmt(n['near_cond'])}.")
        self.say(
            "When lines are nearly parallel, small errors in b become large errors in x (L.07)."
        )
        self.clear()

    def singular(self) -> None:
        """Edge case: a singular matrix."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "S = [[1, 2], [2, 4]]                 # second row = 2 x first",
            "torch.linalg.solve(S, b)",
            *self.wrap(f"# RuntimeError: {n['solve_error']}"),
            f"torch.linalg.solve_ex(S, b).info    # {n['solve_ex_info']}  (no exception)",
            colors={2: t.error_color, 3: t.error_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:-1]))
        self.say("If the two lines are parallel, they never cross, or they are the same line.")
        self.say("The matrix is singular, and solve refuses with an error.")
        self.play(FadeIn(rows[-1]))
        self.say(
            "solve_ex does not raise. It returns info: 0 means success, anything else a problem."
        )
        self.say("That is useful inside a batch, where one bad matrix should not stop the rest.")
        self.clear()

    def wrap(self, text: str, width: int = 62) -> list[str]:
        """Split a long line into lines no longer than width."""
        return textwrap.wrap(text, width, subsequent_indent="#   ")

    def code_beat(self) -> None:
        """Storyboard 5: the code, batches, triangles and a deep-learning use."""
        n, t = self.n, self.theme
        ridge = ", ".join(fmt(v) for v in n["ridge"])
        truth = ", ".join(fmt(v) for v in n["true_w"])
        rows = CodeLines(
            f"torch.linalg.solve(As, bs)    # As: 1000 x 3 x 3 -> {n['batched_shape']}",
            f"all 1000 systems solved: {n['batched_ok']}",
            f"solve_triangular(U, c, upper=True)    # {vec(n['triangular'])}, O(n²)",
            "# ridge regression: one solve",
            "W = torch.linalg.solve(X.T @ X + 0.1 * I, X.T @ y)",
            f"# ({ridge})",
            f"# true weights ({truth})",
            colors={5: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("solve works on batches: a thousand small systems in one call.")
        self.say("For a triangular matrix, solve_triangular substitutes row by row, in O(n²).")
        self.play(FadeIn(rows[3:]))
        self.say("In deep learning: fitting a linear probe on frozen features is one solve.")
        self.say("Ridge regression recovers weights close to the true ones, with no training loop.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("rows: each equation is a line; x is where they cross", 26),
            self.words("columns: x holds the weights that mix A's columns into b", 26),
            self.words("A⁻¹ undoes A, and exists when det A is not 0", 26),
            self.words("use torch.linalg.solve, not inv(A) @ b: faster and more accurate", 26),
            self.words(
                "nearly parallel lines: tiny changes in b move x far",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Solve, don't invert.")
        self.wait(1)
