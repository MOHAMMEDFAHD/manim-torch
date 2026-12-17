"""L.14 Power iteration.

Goal: multiply a vector by A, scale it back to length 1, and repeat. The
arrow swings towards A's dominant eigenvector, and the error shrinks by
|λ2 / λ1| at every step. The Rayleigh quotient v^T A v then reads off the
eigenvalue. Two lines of code, and the idea behind spectral normalization.

Misunderstanding it corrects: that power iteration finds the largest
eigenvalue. It finds the one largest in size. For eigenvalues 3 and -4 it
finds -4, and the arrow flips sign at every step on the way.

Steps: a unit vector multiplied and renormalised, with a trail; the arrow
locking onto (1, 1)/√2 and v^T A v reaching 3; the error on a log scale, a
straight line falling by 1/3 a step; eigenvalues 2.05 and 1.95, where the
same accuracy takes 316 steps instead of 15; eigenvalues 3 and -4; the
edge cases where it never settles; spectral_norm in a linear layer.

Design choices: the current arrow is yellow, A v is blue, and old arrows
stay as a faint trail. The eigen-directions are dashed grey lines.

Limits: only 2 x 2 matrices are drawn. Shifts, inverse iteration and
torch.lobpcg, which find other eigenvalues, are not shown.

Sources: PyTorch docs for ``torch.linalg.vector_norm``,
``torch.linalg.eigh`` and
``torch.nn.utils.parametrizations.spectral_norm``; Trefethen and Bau,
Numerical Linear Algebra, lecture 27; Miyato et al., Spectral
Normalization for Generative Adversarial Networks (2018). Encyclopedia
entry L.14.

Render it with:

    manim -qm gallery/l14_power_iteration.py PowerIterationFilm
"""

from __future__ import annotations

import math
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    NumberPlane,
    Text,
    VGroup,
    VMobject,
    Write,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, TextAxes, get_theme
from manim_torch.core.format import fmt

A_VALUES = [[2.0, 1.0], [1.0, 2.0]]
START = [0.8, -0.6]
CLOSE = [[2.0, 0.05], [0.05, 2.0]]
NEGATIVE = [[3.0, 0.0], [0.0, -4.0]]
NEGATIVE_START = [0.8, 0.6]
SWAP = [[0.0, 1.0], [1.0, 0.0]]
TOL = 1e-6
SHOWN = 7
PLOTTED = 30
SEED = 0


def angle_to(v: torch.Tensor, target: torch.Tensor) -> float:
    """The angle between the lines through v and target, in radians.

    Taken with atan2, which stays accurate for tiny angles, where acos of a
    dot product near 1 does not.
    """
    cross = (v[0] * target[1] - v[1] * target[0]).abs()
    dot = (v @ target).abs()
    return math.atan2(cross.item(), dot.item())


def iterate(a: torch.Tensor, v: torch.Tensor, steps: int) -> list[torch.Tensor]:
    """v, then A v / ||A v||, repeated: every vector along the way."""
    out = [v]
    for _ in range(steps):
        v = a @ v
        v = v / torch.linalg.vector_norm(v)
        out.append(v)
    return out


def steps_to(a: torch.Tensor, v: torch.Tensor, target: torch.Tensor, tol: float) -> int:
    """How many steps until v is within tol radians of target."""
    k = 0
    while angle_to(v, target) > tol:
        v = a @ v
        v = v / torch.linalg.vector_norm(v)
        k += 1
    return k


def l14_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    dt = torch.float64
    a = torch.tensor(A_VALUES, dtype=dt)
    start = torch.tensor(START, dtype=dt)
    values, vectors = torch.linalg.eigh(a)
    top = vectors[:, 1] * torch.sign(vectors[:, 1].sum())
    path = iterate(a, start, PLOTTED)

    close = torch.tensor(CLOSE, dtype=dt)
    close_values, close_vectors = torch.linalg.eigh(close)
    close_top = close_vectors[:, 1]
    close_path = iterate(close, start, PLOTTED)

    neg = torch.tensor(NEGATIVE, dtype=dt)
    neg_path = iterate(neg, torch.tensor(NEGATIVE_START, dtype=dt), 60)

    swap = torch.tensor(SWAP, dtype=dt)
    stuck = iterate(a, torch.tensor([1.0, -1.0], dtype=dt) / math.sqrt(2), 20)[-1]

    with torch.random.fork_rng():
        torch.manual_seed(SEED)
        from torch.nn.utils.parametrizations import spectral_norm

        layer = spectral_norm(torch.nn.Linear(32, 64))
        weight = layer.parametrizations.weight.original.detach()
        x = torch.randn(1, 32)
        estimates = []
        for _ in range(30):
            layer(x)
            p = layer.parametrizations.weight[0]
            estimates.append((p._u @ weight @ p._v).item())
        normalised = torch.linalg.matrix_norm(layer.weight.detach(), 2).item()
    return {
        "a": a,
        "eigvals": values.tolist(),
        "top": top.tolist(),
        "arrows": [v.tolist() for v in path],
        "angles": [math.degrees(angle_to(v, top)) for v in path],
        "errors": [angle_to(v, top) for v in path],
        "rayleigh": [(v @ a @ v).item() for v in path],
        "ratio": (values[0] / values[1]).abs().item(),
        "steps": steps_to(a, start, top, TOL),
        "close_eigvals": close_values.tolist(),
        "close_ratio": (close_values[0] / close_values[1]).abs().item(),
        "close_errors": [angle_to(v, close_top) for v in close_path],
        "close_steps": steps_to(close, start, close_top, TOL),
        "neg_eigvals": torch.linalg.eigvalsh(neg).tolist(),
        "neg_path": [v.tolist() for v in neg_path[:9]],
        "neg_rayleigh": [(v @ neg @ v).item() for v in neg_path],
        "swap_path": [v.tolist() for v in iterate(swap, torch.tensor([1.0, 0.0], dtype=dt), 4)],
        "swap_eigvals": torch.linalg.eigvalsh(swap).tolist(),
        "stuck": stuck.tolist(),
        "sn_true": torch.linalg.matrix_norm(weight, 2).item(),
        "sn_estimates": estimates,
        "sn_normalised": normalised,
    }


def vec(values: list[float]) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in values) + ")"


class PowerIterationFilm(Film):
    """The L.14 film: multiply, renormalise, repeat."""

    film_id = "l14_power_iteration"
    title = "L.14  Power iteration"

    def construct(self) -> None:
        """Play the film."""
        self.n = l14_numbers()
        self.theme = get_theme()
        self.promise()
        self.swing()
        self.lock_on()
        self.error_plot()
        self.largest_in_size()
        self.never_settles()
        self.spectral_norm()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def plane(self, half: float, unit: float, center: Any) -> NumberPlane:
        """A square grid from -half to half, centred at center."""
        t = self.theme
        return NumberPlane(
            x_range=[-half, half, 1],
            y_range=[-half, half, 1],
            x_length=2 * half * unit,
            y_length=2 * half * unit,
            background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.22},
            axis_config={"stroke_color": t.stroke_color, "stroke_opacity": 0.55},
        ).move_to(center)

    def arrow(self, plane: NumberPlane, v: list[float], color: str, width: float = 6) -> Arrow:
        """An arrow from the plane's origin to v."""
        return Arrow(
            plane.c2p(0, 0),
            plane.c2p(*v),
            buff=0,
            color=color,
            stroke_width=width,
            max_tip_length_to_length_ratio=0.18,
        )

    def eigen_lines(self, plane: NumberPlane, directions: list[list[float]]) -> VGroup:
        """Dashed grey lines through the origin, along each direction."""
        half = plane.x_range[1]
        lines = VGroup()
        for x, y in directions:
            s = half / max(abs(x), abs(y))
            lines.add(
                DashedLine(
                    plane.c2p(-s * x, -s * y),
                    plane.c2p(s * x, s * y),
                    color=self.theme.muted_text_color,
                    stroke_width=2,
                )
            )
        return lines

    def readout(self, lines: list[tuple[str, str | None]], at: Any) -> VGroup:
        """A few lines of monospace text, left-aligned, centred at at."""
        return (
            VGroup(*(self.mono(text, 22, color) for text, color in lines))
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(at)
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("Multiply by A. Scale back to length 1. Repeat.", 30),
            self.words(
                "The arrow finds A's strongest direction on its own.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Power iteration: the simplest way to find an eigenvector, two lines of code.")
        self.play(FadeOut(lines))

    # 1. The swing.
    def swing(self) -> None:
        """Storyboard 1 and 2: multiply, renormalise, repeat, with a trail."""
        n, t = self.n, self.theme
        yellow, blue = t.highlight_color, t.forward_color
        plane = self.plane(3.2, 0.88, LEFT * 3.3 + DOWN * 0.3)
        circle = Circle(radius=plane.get_x_unit_size(), color=t.stroke_color, stroke_width=2)
        circle.move_to(plane.c2p(0, 0))
        a = VGroup(self.mono("A =", 26), BracketMatrix(n["a"], font_size=28)).arrange(
            RIGHT, buff=0.25
        )
        a.move_to(RIGHT * 3.6 + UP * 1.7)
        self.play(Create(plane), Create(circle), FadeIn(a))
        path, angles, rayleigh = n["arrows"], n["angles"], n["rayleigh"]
        v = self.arrow(plane, path[0], yellow)
        self.play(Create(v))
        board = self.readout(
            [
                ("k = 0", None),
                (f"angle  {fmt(angles[0])}°", None),
                (f"vᵀAv   {fmt(rayleigh[0])}", None),
            ],
            RIGHT * 3.6 + DOWN * 0.3,
        )
        self.play(FadeIn(board))
        self.say(f"Start with a unit vector, {vec(path[0])}. The circle marks length 1.")
        a_np = n["a"]
        trail = VGroup()
        for k in range(1, SHOWN + 1):
            prev = torch.tensor(path[k - 1], dtype=a_np.dtype)
            av = (a_np @ prev).tolist()
            long = self.arrow(plane, av, blue)
            fast = k > 3
            self.play(FadeIn(long), run_time=0.4 if fast else 0.8)
            if k == 1:
                self.say("Multiply by A. The arrow turns, and grows.")
            short = self.arrow(plane, path[k], yellow)
            ghost = v.copy().set_opacity(0.25).set_stroke(width=3)
            trail.add(ghost)
            self.add(ghost)
            new_board = self.readout(
                [
                    (f"k = {k}", None),
                    (f"angle  {fmt(angles[k])}°", yellow),
                    (f"vᵀAv   {fmt(rayleigh[k])}", None),
                ],
                board.get_center(),
            )
            self.play(
                long.animate.become(short),
                FadeOut(v),
                board.animate.become(new_board),
                run_time=0.4 if fast else 0.8,
            )
            self.remove(long)
            v = short
            self.add(v)
            if k == 1:
                self.say("Divide by its length: back on the circle. That is one step.")
            elif k == 2:
                self.say("Again. Each step pulls the arrow further the same way.")
            elif k == 3:
                self.say(
                    f"The angle to the target: {fmt(angles[0])}°, {fmt(angles[1])}°, "
                    f"{fmt(angles[2])}°, {fmt(angles[3])}°."
                )
        self.say(
            f"After {SHOWN} steps it is {fmt(angles[SHOWN])}° away. The trail shows the swing."
        )
        self.stage = VGroup(plane, circle, a, board, trail, v)
        self.plane_ = plane

    # 2. Locked on.
    def lock_on(self) -> None:
        """Storyboard 3: the arrow locks onto (1, 1)/√2."""
        n, t = self.n, self.theme
        plane = self.plane_
        small, big = n["eigvals"]
        top = n["top"]
        lines = self.eigen_lines(plane, [top, [top[1], -top[0]]])
        self.play(Create(lines))
        facts = self.readout(
            [
                (f"eigenvalues {fmt(small)} and {fmt(big)}", None),
                (f"top eigenvector {vec(top)}", t.highlight_color),
            ],
            RIGHT * 3.6 + DOWN * 2.1,
        )
        self.play(FadeIn(facts))
        self.say("The dashed lines are A's eigenvectors, from torch.linalg.eigh.")
        self.say(f"The arrow has locked onto the one with the bigger eigenvalue, {fmt(big)}.")
        self.say(
            f"And vᵀAv, the Rayleigh quotient, has climbed to {fmt(self.n['rayleigh'][SHOWN])}."
        )
        self.mark_poster()
        self.say("So the arrow gives the eigenvector, and vᵀAv gives its eigenvalue.")
        self.clear()

    # 3. The error plot.
    def error_plot(self) -> None:
        """Storyboard 4 and 5: a straight line on a log scale; a close gap."""
        n, t = self.n, self.theme
        blue = t.forward_color
        labels = {0: "1", -2: "1e-2", -4: "1e-4", -6: "1e-6", -8: "1e-8"}
        axes = TextAxes(
            (0, PLOTTED),
            (-9, 1),
            x_labels=[0, 10, 20, 30],
            y_labels=labels,
            x_length=7.5,
            y_length=4.8,
        ).move_to(LEFT * 2.2 + DOWN * 0.2)
        x_name = self.mono("step k", 20, t.muted_text_color).next_to(axes.x_axis, RIGHT, buff=0.2)
        y_name = self.mono("angle error (radians)", 20, t.muted_text_color).next_to(
            axes, UP, buff=0.15
        )
        self.play(Create(axes), FadeIn(x_name), FadeIn(y_name))

        def curve(errors: list[float], color: str) -> VGroup:
            points = [axes.c2p(k, math.log10(e)) for k, e in enumerate(errors) if e > 1e-9]
            line = VMobject(color=color, stroke_width=4).set_points_as_corners(points)
            dots = VGroup(*(Dot(p, radius=0.05, color=color) for p in points))
            return VGroup(line, dots)

        fast = curve(n["errors"], blue)
        self.play(Create(fast), run_time=2)
        self.say("The same error, on a log scale: a straight line.")
        note = self.readout(
            [
                (f"each step x {fmt(n['ratio'])}", blue),
                (f"λ2 / λ1 = {fmt(n['eigvals'][0])} / {fmt(n['eigvals'][1])}", blue),
                (f"{n['steps']} steps to 1e-6", blue),
            ],
            RIGHT * 4.4 + UP * 0.25,
        )
        self.play(FadeIn(note))
        self.say(f"Every step multiplies the error by λ2 / λ1 = {fmt(n['ratio'])}.")
        self.say(f"So {n['steps']} steps reach an error of one in a million.")
        slow = curve(n["close_errors"], t.text_color)
        s1, s2 = n["close_eigvals"]
        note2 = self.readout(
            [
                (f"eigenvalues {fmt(s2)} and {fmt(s1)}", None),
                (f"each step x {fmt(n['close_ratio'])}", None),
                (f"{n['close_steps']} steps to 1e-6", t.error_color),
            ],
            RIGHT * 4.4 + DOWN * 1.75,
        )
        self.play(Create(slow), FadeIn(note2), run_time=2)
        self.say(f"Now a matrix whose eigenvalues are close: {fmt(s2)} and {fmt(s1)}.")
        self.say(f"The line is almost flat. The same accuracy takes {n['close_steps']} steps.")
        self.say("The bigger the gap between the top two eigenvalues, the faster it works.")
        self.clear()

    # 4. The misconception.
    def largest_in_size(self) -> None:
        """Misconception: it finds the largest in size, not the largest."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        plane = self.plane(1.6, 1.6, LEFT * 3.3 + DOWN * 0.3)
        lines = self.eigen_lines(plane, [[1.0, 0.0], [0.0, 1.0]])
        m = VGroup(
            self.mono("C =", 26), BracketMatrix(torch.tensor(NEGATIVE), font_size=28)
        ).arrange(RIGHT, buff=0.25)
        m.move_to(RIGHT * 3.6 + UP * 1.7)
        self.play(Create(plane), Create(lines), FadeIn(m))
        lo, hi = n["neg_eigvals"]
        self.say("A common belief: power iteration finds the largest eigenvalue.")
        self.say(f"C has eigenvalues {fmt(hi)} and {fmt(lo)}. The largest is {fmt(hi)}.")
        path = n["neg_path"]
        v = self.arrow(plane, path[0], yellow)
        ray = n["neg_rayleigh"]
        board = self.readout([(f"vᵀCv  {fmt(ray[0])}", None)], RIGHT * 3.6 + DOWN * 0.2)
        self.play(Create(v), FadeIn(board))
        for k in range(1, len(path)):
            new = self.arrow(plane, path[k], yellow)
            ghost = v.copy().set_opacity(0.2).set_stroke(width=3)
            self.add(ghost)
            new_board = self.readout([(f"vᵀCv  {fmt(ray[k])}", None)], board.get_center())
            self.play(
                v.animate.become(new),
                board.animate.become(new_board),
                run_time=0.5,
            )
            if k == 2:
                self.say("Watch the arrow: it flips up and down at every step.")
        final = self.readout(
            [
                (f"after {len(ray) - 1} steps: vᵀCv = {fmt(ray[-1])}", t.error_color),
                (f"eigvalsh(C).max() = {fmt(hi)}", None),
            ],
            RIGHT * 3.6 + DOWN * 1.3,
        )
        self.play(FadeIn(final))
        self.say(
            f"It heads to the eigenvalue {fmt(lo)}, because |{fmt(lo)}| is bigger than {fmt(hi)}."
        )
        self.say(
            "A negative eigenvalue flips the sign every step. The line is right, the sign flips."
        )
        self.say("Power iteration finds the eigenvalue largest in size.")
        self.clear()

    def never_settles(self) -> None:
        """Edge cases: equal sizes, and a start with nothing along the target."""
        n, t = self.n, self.theme
        swap = " -> ".join(vec(v) for v in n["swap_path"])
        lo, hi = n["swap_eigvals"]
        rows = CodeLines(
            f"S = [[0, 1], [1, 0]]      # eigenvalues {fmt(hi)} and {fmt(lo)}",
            f"{swap}",
            "A = [[2, 1], [1, 2]],  v0 = (1, -1)/√2",
            f"after 20 steps: {vec(n['stuck'])}      # never moved",
            colors={1: t.error_color, 3: t.error_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: two eigenvalues of the same size, 1 and -1.")
        self.say("Nothing wins. The vector bounces between two directions forever.")
        self.play(FadeIn(rows[2:]))
        self.say("Another: start with no part at all along the target. It can never get there.")
        self.say("That is why the start is usually random: the chance of exactly zero is nil.")
        self.clear()

    def spectral_norm(self) -> None:
        """Storyboard 6: spectral normalization runs one step per forward pass."""
        n, t = self.n, self.theme
        est = n["sn_estimates"]
        rows = CodeLines(
            "layer = spectral_norm(nn.Linear(32, 64))",
            "# each forward pass in training: one power-iteration step on W",
            f"after 1 pass:    σ ≈ {fmt(est[0], 5)}",
            f"after 5 passes:  σ ≈ {fmt(est[4], 5)}",
            f"after 30 passes: σ ≈ {fmt(est[29], 5)}",
            f"matrix_norm(W, 2) = {fmt(n['sn_true'], 5)}",
            f"largest singular value of the layer's weight: {fmt(n['sn_normalised'], 3)}",
            colors={4: t.highlight_color, 5: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(
            "In deep learning: spectral normalization stops a layer stretching its inputs too much."
        )
        self.say("It needs W's largest singular value, σ. Power iteration on W gives it cheaply.")
        self.play(FadeIn(rows[2:6]))
        self.say("PyTorch keeps the vectors between calls and does one step per forward pass.")
        self.say("Training runs thousands of passes, so σ stays accurate almost for free.")
        self.play(FadeIn(rows[6]))
        self.say("The layer divides W by σ, so its largest singular value is 1. GANs use this.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("v ← A v / ||A v||, repeated", 26),
            self.words("the arrow turns to the dominant eigenvector; vᵀAv gives λ", 26),
            self.words("error shrinks by |λ2 / λ1| a step: a straight line on a log scale", 26),
            self.words("spectral_norm does one step per forward pass", 26),
            self.words(
                "it finds the eigenvalue largest in size, not the largest",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Multiply, normalise, repeat.")
        self.wait(1)
