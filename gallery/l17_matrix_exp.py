"""L.17 Matrix exponential and powers.

Goal: a matrix A defines a flow. Every point x moves with velocity A x, and
after time t it has been carried to e^(tA) x. torch.linalg.matrix_exp
computes e^(tA) directly. A skew-symmetric A gives a rotation, complex
eigenvalues with a negative real part give a spiral, a nilpotent A gives a
shear. Whole-number powers A^k are the step-by-step version of the same
idea.

Misunderstanding it corrects: that e^A means e to the power of each entry.
torch.exp does that, and for a quarter-turn generator it gives
[[1, 0.456], [2.19, 1]], which is not a rotation at all.
torch.linalg.matrix_exp gives the 45 degree rotation.

Steps: the field A x; one point carried round a circle by e^(tA); the whole
grid turning; a spiral sink and a shear; the misconception; e^(A+B) against
e^A e^B for matrices that don't commute, and det e^A = e^(tr A); the series,
and why PyTorch doesn't sum it as it stands; powers of the Fibonacci
matrix; an orthogonal layer built with matrix_exp.

Design choices: the field arrows are grey, the moving grid blue, the point
and its trail yellow. Errors are vermilion.

Limits: only 2 x 2 matrices are drawn. The scaling and squaring algorithm
PyTorch uses is named, not shown step by step.

Sources: PyTorch docs for ``torch.linalg.matrix_exp``,
``torch.linalg.matrix_power`` and
``torch.nn.utils.parametrizations.orthogonal``; Moler and Van Loan,
Nineteen Dubious Ways to Compute the Exponential of a Matrix (2003);
Strang, Introduction to Linear Algebra, chapter 6. Encyclopedia entry L.17.

Render it with:

    manim -qm gallery/l17_matrix_exp.py MatrixExpFilm
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    NumberPlane,
    Text,
    TracedPath,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

DT = torch.float64
TURN = [[0.0, -1.0], [1.0, 0.0]]
SPIRAL = [[-0.25, -1.0], [1.0, -0.25]]
SHEAR = [[0.0, 1.0], [0.0, 0.0]]
START = [2.0, 0.0]
FAR = [[-20.0, 1.0], [0.0, -20.0]]
TERMS = 10
FIB = [[1, 1], [1, 0]]
POWER = 10
SHEAR_T = 0.75
SEED = 0


def flow(a: list[list[float]], t: float) -> torch.Tensor:
    """e^(t A), from torch.linalg.matrix_exp."""
    return torch.linalg.matrix_exp(t * torch.tensor(a, dtype=DT))


def series(a: torch.Tensor, terms: int) -> torch.Tensor:
    """I + A + A²/2! + ... up to A^terms / terms!, summed as written."""
    term = torch.eye(a.shape[0], dtype=a.dtype)
    total = term.clone()
    for k in range(1, terms + 1):
        term = term @ a / k
        total = total + term
    return total


def l17_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    turn = torch.tensor(TURN, dtype=DT)
    quarter = turn * math.pi / 4
    rot = torch.linalg.matrix_exp(quarter)
    spiral = torch.tensor(SPIRAL, dtype=DT)
    shear = torch.tensor(SHEAR, dtype=DT)
    a = torch.tensor(SHEAR, dtype=DT)
    b = a.T.clone()
    x = torch.tensor([[0.3, 1.2], [-0.7, 0.5]], dtype=DT)
    far = torch.tensor(FAR, dtype=DT)
    fib = torch.tensor(FIB)

    with torch.random.fork_rng():
        torch.manual_seed(SEED)
        from torch.nn.utils.parametrizations import orthogonal

        layer = orthogonal(torch.nn.Linear(4, 4), orthogonal_map="matrix_exp")
        w = layer.weight.detach()
    return {
        "rot": rot,
        "rot_det": torch.linalg.det(rot).item(),
        "rot_orth": bool(torch.allclose(rot.T @ rot, torch.eye(2, dtype=DT))),
        "entrywise": torch.exp(quarter),
        "spiral_eig": torch.linalg.eigvals(spiral).tolist(),
        "spiral_end": (flow(SPIRAL, 6.0) @ torch.tensor(START, dtype=DT)).tolist(),
        "shear_exp": torch.linalg.matrix_exp(SHEAR_T * shear),
        "shear_sq": (shear @ shear).tolist(),
        "series_err": [(series(quarter, k) - rot).norm().item() for k in range(1, TERMS + 1)],
        "far_series": series(far, 150)[0, 0].item(),
        "far_exp": torch.linalg.matrix_exp(far)[0, 0].item(),
        "sum_exp": torch.linalg.matrix_exp(a + b),
        "exp_prod": torch.linalg.matrix_exp(a) @ torch.linalg.matrix_exp(b),
        "commute": bool(torch.equal(a @ b, b @ a)),
        "det_exp": torch.linalg.det(torch.linalg.matrix_exp(x)).item(),
        "exp_tr": math.exp(x.trace().item()),
        "fib_power": torch.linalg.matrix_power(fib, POWER),
        "fib_inverse": torch.linalg.matrix_power(fib.to(DT), -1),
        "orth_err": (w.T @ w - torch.eye(4)).abs().max().item(),
    }


class MatrixExpFilm(Film):
    """The L.17 film: a matrix as a flow."""

    film_id = "l17_matrix_exp"
    title = "L.17  Matrix exponential and powers"

    def construct(self) -> None:
        """Play the film."""
        self.n = l17_numbers()
        self.theme = get_theme()
        self.promise()
        self.field_and_point()
        self.grid_flows()
        self.not_entrywise()
        self.rules()
        self.the_series()
        self.powers()
        self.orthogonal()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def plane(self) -> NumberPlane:
        """The grid every flow is drawn on, on the left."""
        t = self.theme
        return NumberPlane(
            x_range=[-3, 3, 1],
            y_range=[-3, 3, 1],
            x_length=5.4,
            y_length=5.4,
            background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.18},
            axis_config={"stroke_color": t.stroke_color, "stroke_opacity": 0.45},
        ).move_to(LEFT * 3.3 + DOWN * 0.3)

    def field(self, plane: NumberPlane, a: list[list[float]]) -> VGroup:
        """Short grey arrows showing the velocity A x at grid points."""
        m = np.array(a)
        arrows = VGroup()
        for x in np.arange(-2.5, 2.6, 0.833):
            for y in np.arange(-2.5, 2.6, 0.833):
                v = m @ np.array([x, y])
                size = np.linalg.norm(v)
                if size < 1e-9:
                    continue
                step = v / size * min(0.35, 0.18 * size)
                arrows.add(
                    Arrow(
                        plane.c2p(x, y),
                        plane.c2p(x + step[0], y + step[1]),
                        buff=0,
                        color=self.theme.muted_text_color,
                        stroke_width=2,
                        max_tip_length_to_length_ratio=0.4,
                        stroke_opacity=0.7,
                    )
                )
        return arrows

    def moved_grid(self, plane: NumberPlane, m: np.ndarray) -> VGroup:
        """The lines x = -2..2 and y = -2..2, each point carried by m."""
        lines = VGroup()
        samples = np.linspace(-2, 2, 17)
        for c in range(-2, 3):
            for pts in (
                [(s, float(c)) for s in samples],
                [(float(c), s) for s in samples],
            ):
                moved = [plane.c2p(*(m @ np.array(p))) for p in pts]
                line = VMobject(color=self.theme.forward_color, stroke_width=2.5)
                lines.add(line.set_points_as_corners(moved))
        return lines

    def matrix_card(self, name: str, values: torch.Tensor, at: Any) -> VGroup:
        """A name, an equals sign and the matrix, centred at at."""
        return (
            VGroup(self.mono(f"{name} =", 24), BracketMatrix(values, font_size=24))
            .arrange(RIGHT, buff=0.2)
            .move_to(at)
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A matrix can be a flow: every point moving with velocity A x.", 30),
            self.words(
                "e^(tA) tells you where everything is after time t.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("torch.linalg.matrix_exp computes it. Rotations, spirals and shears all come out.")
        self.play(FadeOut(lines))

    # 1 and 2. The field, and one point.
    def field_and_point(self) -> None:
        """Storyboard 1 and 2: the field A x, and x(t) = e^(tA) x0."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        plane = self.plane()
        arrows = self.field(plane, TURN)
        card = self.matrix_card("A", torch.tensor(TURN), RIGHT * 3.6 + UP * 1.8)
        self.play(Create(plane), FadeIn(card))
        self.play(FadeIn(arrows), run_time=1.5)
        self.say("Each grey arrow is A x at that point: the velocity a point there would have.")
        self.say("For this A, every arrow points round the origin.")
        time = ValueTracker(0.0)

        def where() -> np.ndarray:
            return plane.c2p(*(flow(TURN, time.get_value()) @ torch.tensor(START, dtype=DT)))

        dot = always_redraw(lambda: Dot(where(), color=yellow, radius=0.09))
        trail = TracedPath(dot.get_center, stroke_color=yellow, stroke_width=4)
        clock = always_redraw(
            lambda: self.mono(f"t = {time.get_value():.2f}", 24).move_to(RIGHT * 3.6 + UP * 0.2)
        )
        self.add(trail, dot, clock)
        self.say(f"Drop a point at {tuple(int(v) for v in START)} and let it move with the arrows.")
        self.play(time.animate.set_value(math.pi / 4), run_time=2)
        rot = self.matrix_card("e^(πA/4)", n["rot"], RIGHT * 3.6 + DOWN * 1.1)
        self.play(FadeIn(rot))
        self.say("At t = π/4 it has turned 45 degrees. matrix_exp(π/4 · A) is that rotation.")
        self.play(time.animate.set_value(2 * math.pi), run_time=4)
        self.say(
            f"Keep going: a full circle. e^(tA) is orthogonal, with det = {fmt(n['rot_det'])}."
        )
        self.clear()

    # 3 and 4. The whole grid.
    def grid_flows(self) -> None:
        """Storyboard 3 and 4: the grid flows; a spiral; a shear."""
        n, t = self.n, self.theme
        plane = self.plane()
        self.play(Create(plane))
        eig = n["spiral_eig"][0]
        pair = f"{fmt(eig.real)} ± {fmt(abs(eig.imag))}i"
        cases = [
            (TURN, math.pi / 3, "turn", "The whole grid at once: e^(tA) carries every line round."),
            (
                SPIRAL,
                6.0,
                "spiral",
                f"Eigenvalues {pair}: it turns, and {fmt(eig.real)} pulls it in. A spiral sink.",
            ),
            (SHEAR, SHEAR_T, "shear", "A nilpotent A: A² = 0. The flow just slides the top along."),
        ]
        for a, end, name, words in cases:
            time = ValueTracker(0.0)
            arrows = self.field(plane, a)
            grid = always_redraw(
                lambda a=a, time=time: self.moved_grid(plane, flow(a, time.get_value()).numpy())
            )
            card = self.matrix_card("A", torch.tensor(a), RIGHT * 3.6 + UP * 1.8)
            tag = self.mono(name, 24, t.highlight_color).next_to(card, DOWN, buff=0.4)
            self.play(FadeIn(arrows), FadeIn(card), FadeIn(tag))
            self.add(grid)
            self.say(words)
            self.play(time.animate.set_value(end), run_time=4)
            if name == "spiral":
                self.mark_poster()
            if name == "shear":
                label = f"e^({fmt(SHEAR_T)}A)"
                shear = self.matrix_card(label, n["shear_exp"], RIGHT * 3.6 + DOWN * 1.0)
                self.play(FadeIn(shear))
                self.say("The series stops after two terms: e^(tA) = I + tA, exactly.")
            self.play(FadeOut(grid), FadeOut(arrows), FadeOut(card), FadeOut(tag))
            self.remove(grid)
        self.clear()

    def not_entrywise(self) -> None:
        """The misconception: e^A is not e to each entry."""
        n, t = self.n, self.theme
        a = self.matrix_card("π/4 · A", torch.tensor(TURN) * math.pi / 4, UP * 1.5)
        wrong = self.matrix_card("torch.exp", n["entrywise"], LEFT * 3.4 + DOWN * 0.9)
        right = self.matrix_card("matrix_exp", n["rot"], RIGHT * 3.4 + DOWN * 0.9)
        wrong[0].set_color(t.error_color)
        right[0].set_color(t.highlight_color)
        self.play(FadeIn(a))
        self.say("A common belief: e^A means e to the power of each entry.")
        self.play(FadeIn(wrong))
        self.say("That is torch.exp. It gives this matrix: not a rotation, not even orthogonal.")
        self.play(FadeIn(right))
        self.say("torch.linalg.matrix_exp sums the whole series I + A + A²/2! + ...")
        self.say("and gives the 45 degree rotation. Same symbol, different function.")
        self.clear()

    def rules(self) -> None:
        """Edge case: e^(A+B) is not e^A e^B unless A and B commute."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "A = [[0, 1], [0, 0]]    B = [[0, 0], [1, 0]]",
            f"A @ B == B @ A: {n['commute']}",
            "matrix_exp(A + B)                = " + self.flat(n["sum_exp"]),
            "matrix_exp(A) @ matrix_exp(B)    = " + self.flat(n["exp_prod"]),
            "# always true:  det(e^X) = e^(trace X)",
            f"# X = [[0.3, 1.2], [-0.7, 0.5]]:  {fmt(n['det_exp'])} = {fmt(n['exp_tr'])}",
            colors={2: t.error_color, 3: t.error_color, 5: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: for numbers, e^(a+b) = e^a e^b. For matrices only if AB = BA.")
        self.play(FadeIn(rows[2:4]))
        self.say("These two don't commute, and the two answers differ.")
        self.play(FadeIn(rows[4:]))
        self.say("One rule always holds: det e^X = e^(trace X). So e^X is never singular.")
        self.clear()

    def flat(self, m: torch.Tensor) -> str:
        """A 2 x 2 matrix on one line."""
        rows = ("[" + ", ".join(fmt(v + 0.0) for v in row) + "]" for row in m.tolist())
        return "[" + ", ".join(rows) + "]"

    def the_series(self) -> None:
        """The series, and why PyTorch doesn't sum it as written."""
        n, t = self.n, self.theme
        errs = n["series_err"]
        rows = CodeLines(
            "e^A = I + A + A²/2! + A³/3! + ...      A = π/4 · turn",
            f"  2 terms: error {fmt(errs[1])}    4 terms: {fmt(errs[3])}",
            f"  8 terms: error {fmt(errs[7])}   10 terms: {fmt(errs[9])}",
            "A = [[-20, 1], [0, -20]]",
            f"  series, 150 terms:   e^A[0, 0] = {fmt(n['far_series'])}",
            f"  torch.linalg.matrix_exp:         {fmt(n['far_exp'])}",
            colors={4: t.error_color, 5: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("For a small A, the series settles fast. Ten terms give nine digits.")
        self.play(FadeIn(rows[3:]))
        self.say("For a big A, the terms grow to millions before they shrink, and cancel badly.")
        self.say("The sum comes out nearly three times too big.")
        self.say("PyTorch scales A down, uses a short series, then squares back up.")
        self.clear()

    def powers(self) -> None:
        """Storyboard 5: whole-number powers, with the Fibonacci matrix."""
        n, t = self.n, self.theme
        fib = self.matrix_card("F", torch.tensor(FIB, dtype=DT), LEFT * 4.0 + UP * 0.8)
        power = self.matrix_card(f"F^{POWER}", n["fib_power"].to(DT), UP * 0.8 + RIGHT * 0.4)
        inv = self.matrix_card("F^-1", n["fib_inverse"], RIGHT * 4.6 + UP * 0.8)
        code = self.mono(f"torch.linalg.matrix_power(F, {POWER})", 22, t.highlight_color).move_to(
            DOWN * 1.3
        )
        self.play(FadeIn(fib))
        self.say("The step-by-step version: multiply by A once per step, A^k after k steps.")
        self.play(FadeIn(power), FadeIn(code))
        f = n["fib_power"]
        nums = f"{int(f[1, 1])}, {int(f[0, 1])} and {int(f[0, 0])}"
        self.say(f"F^{POWER} holds the Fibonacci numbers {nums}.")
        self.play(FadeIn(inv))
        self.say("matrix_power also takes negative powers: it inverts first.")
        self.clear()

    def orthogonal(self) -> None:
        """A deep-learning use: orthogonal weights from matrix_exp."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "from torch.nn.utils.parametrizations import orthogonal",
            'layer = orthogonal(nn.Linear(4, 4), orthogonal_map="matrix_exp")',
            "# W = matrix_exp(S), S skew-symmetric, learned freely",
            f"max |Wᵀ W - I| = {fmt(n['orth_err'])}",
            colors={3: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("In deep learning: some layers must stay orthogonal, as in RNNs that keep norms.")
        self.play(FadeIn(rows[2:]))
        self.say("The model learns any skew-symmetric S. matrix_exp turns it into a rotation.")
        self.say("Gradient steps can't break the orthogonality: it comes from the map itself.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("x(t) = e^(tA) x0 follows the field A x", 26),
            self.words("skew-symmetric A: rotation; -0.25 ± i: spiral; A² = 0: shear", 26),
            self.words("e^(A+B) = e^A e^B only when A and B commute", 26),
            self.words("matrix_power: the step-by-step version, A^k", 26),
            self.words(
                "torch.exp is entry by entry; matrix_exp is the real e^A",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("A matrix moves things. The exponential says how far, after any time.")
        self.wait(1)
