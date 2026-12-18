"""L.07 Matrix norms and the condition number.

Goal: a matrix norm measures how big a matrix is, and the most useful one is
the largest stretch: ‖A‖₂ = sigma_max, the long semi-axis of the ellipse A makes
from the unit circle. The ratio of the longest to the shortest stretch,
κ = sigma_max / sigma_min, is the condition number: when you solve Ax = b, a small
relative error in b can come out of the solve up to κ times larger.

Misunderstanding it corrects: that torch.linalg.matrix_norm(A) is the
2-norm. By default it is the Frobenius norm, the square root of the sum of
all squared entries. For the 100 x 100 identity that is 10, while the
largest stretch is 1.

Steps: the unit circle mapped by A to an ellipse; its semi-axes sigma_max and
sigma_min, with ‖A‖₂ = sigma_max; the spectral, Frobenius and nuclear norms built
from the same two singular values, plus the 1- and inf-norms; the default
of matrix_norm; an error disc around b pulled back through A⁻¹ into a thin
ellipse, whose worst case grows the relative error by exactly κ; a family of
nearly singular matrices whose ellipse flattens while κ climbs by tens;
cond of a singular matrix; spectral normalisation in deep learning.

Design choices: the long semi-axis is yellow and the short one blue, in
every beat. Errors are vermilion. The error demo uses two planes side by
side, b-space on the right and x-space on the left, so you can see the disc
go in round and come out stretched.

Limits: the error disc is drawn much larger than a real rounding error so it
is visible; the ratio it shows does not depend on its size.

Sources: PyTorch docs for ``torch.linalg.matrix_norm``,
``torch.linalg.cond``, ``torch.linalg.solve`` and
``torch.nn.utils.parametrizations.spectral_norm``; Trefethen and Bau,
Numerical Linear Algebra, lectures 3 and 12; Miyato et al., "Spectral
Normalization for Generative Adversarial Networks" (2018). Encyclopedia
entry L.07.

Render it with:

    manim -qm gallery/l07_condition.py ConditionFilm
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
    ApplyMatrix,
    Arrow,
    Circle,
    Create,
    CurvedArrow,
    Dot,
    FadeIn,
    FadeOut,
    NumberPlane,
    ParametricFunction,
    Rectangle,
    Text,
    Transform,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

MAP = [[1.6, 1.2], [0.4, 0.9]]
B_LENGTH = 2.0  # |b| in the error demo
RADIUS = 0.35  # radius of the error disc around b
SQUEEZE = [1.0, 0.1, 0.01, 0.001]  # A_t = [[1, 1], [1, 1 + t]]
SEED = 0


def squeezed(t: float) -> torch.Tensor:
    """[[1, 1], [1, 1 + t]]: singular at t = 0."""
    return torch.tensor([[1.0, 1.0], [1.0, 1.0 + t]], dtype=torch.float64)


def l07_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(MAP, dtype=torch.float64)
    u, s, vh = torch.linalg.svd(a)
    norms = {
        "2": torch.linalg.matrix_norm(a, ord=2).item(),
        "-2": torch.linalg.matrix_norm(a, ord=-2).item(),
        "fro": torch.linalg.matrix_norm(a, ord="fro").item(),
        "nuc": torch.linalg.matrix_norm(a, ord="nuc").item(),
        "1": torch.linalg.matrix_norm(a, ord=1).item(),
        "inf": torch.linalg.matrix_norm(a, ord=math.inf).item(),
        "default": torch.linalg.matrix_norm(a).item(),
        "entries": a.pow(2).sum().sqrt().item(),
    }
    eye = torch.eye(100, dtype=torch.float64)

    # The worst case: b along u1, the error along u2.
    b = B_LENGTH * u[:, 0]
    db = RADIUS * u[:, 1]
    x = torch.linalg.solve(a, b)
    dx = torch.linalg.solve(a, b + db) - x
    rel_in = (db.norm() / b.norm()).item()
    rel_out = (dx.norm() / x.norm()).item()

    family = []
    for t in SQUEEZE:
        m = squeezed(t)
        sv = torch.linalg.svdvals(m)
        family.append(
            {
                "t": t,
                "smax": sv[0].item(),
                "smin": sv[1].item(),
                "cond": torch.linalg.cond(m).item(),
            }
        )
    singular = squeezed(0.0)

    torch.manual_seed(SEED)
    layer = torch.nn.utils.parametrizations.spectral_norm(torch.nn.Linear(8, 8))
    before = torch.linalg.matrix_norm(layer.parametrizations.weight.original, ord=2).item()
    for _ in range(20):
        layer(torch.randn(1, 8))
    layer.eval()
    after = torch.linalg.matrix_norm(layer.weight, ord=2).item()
    return {
        "a": a,
        "u": u,
        "s": s.tolist(),
        "v": vh.T,
        "a_inv": torch.linalg.inv(a),
        "norms": norms,
        "cond": torch.linalg.cond(a).item(),
        "eye_default": torch.linalg.matrix_norm(eye).item(),
        "eye_two": torch.linalg.matrix_norm(eye, ord=2).item(),
        "b": b.tolist(),
        "x": x.tolist(),
        "rel_in": rel_in,
        "rel_out": rel_out,
        "growth": rel_out / rel_in,
        "family": family,
        "singular_cond": torch.linalg.cond(singular).item(),
        "singular_smin": torch.linalg.svdvals(singular)[1].item(),
        "spectral_before": before,
        "spectral_after": after,
    }


class ConditionFilm(Film):
    """The L.07 film: the longest stretch, and how errors grow in a solve."""

    film_id = "l07_condition"
    title = "L.07  Matrix norms and the condition number"

    def construct(self) -> None:
        """Play the film."""
        self.n = l07_numbers()
        self.theme = get_theme()
        self.promise()
        self.stretch()
        self.norm_family()
        self.default_norm()
        self.error_disc()
        self.near_singular()
        self.deep_learning()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def plane(self, center: Any, half: float = 2.5, unit: float = 1.0) -> NumberPlane:
        """A square grid centred at center."""
        t = self.theme
        return NumberPlane(
            x_range=[-half, half, 1],
            y_range=[-half, half, 1],
            x_length=2 * half * unit,
            y_length=2 * half * unit,
            background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.22},
            axis_config={"stroke_color": t.stroke_color, "stroke_opacity": 0.55},
        ).move_to(center)

    def ellipse(
        self,
        plane: NumberPlane,
        m: torch.Tensor,
        center: Any = (0, 0),
        radius: float = 1.0,
        color: str | None = None,
    ) -> ParametricFunction:
        """The image of a circle of this radius under m, drawn around center."""
        mat = m.numpy()
        cx, cy = center

        def point(angle: float) -> np.ndarray:
            px, py = mat @ np.array([radius * math.cos(angle), radius * math.sin(angle)])
            return plane.c2p(cx + px, cy + py)

        return ParametricFunction(
            point, t_range=[0, 2 * math.pi], color=color or self.theme.text_color, stroke_width=4
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("How big is a matrix? How far can it stretch a vector?", 30),
            self.words(
                "And how much can it blow up an error when you solve with it?",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Matrix norms measure size. The condition number measures sensitivity.")
        self.say("Both come straight from the singular values of L.15.")
        self.play(FadeOut(lines))

    # 1 and 2. The stretch.
    def stretch(self) -> None:
        """Storyboard 1 and 2: circle to ellipse, ‖A‖₂ = sigma_max."""
        n, t = self.n, self.theme
        yellow, blue = t.highlight_color, t.forward_color
        plane = self.plane(LEFT * 3.4 + DOWN * 0.35)
        circle = Circle(radius=plane.x_axis.unit_size, color=t.text_color, stroke_width=4).move_to(
            plane.c2p(0, 0)
        )
        card = VGroup(self.mono("A =", 24), BracketMatrix(n["a"], font_size=24)).arrange(
            RIGHT, buff=0.2
        )
        card.move_to(RIGHT * 3.4 + UP * 1.8)
        self.play(Create(plane), FadeIn(card))
        self.play(Create(circle))
        self.say("Start with every vector of length 1: the unit circle.")
        self.play(ApplyMatrix(n["a"].numpy(), circle, about_point=plane.c2p(0, 0)), run_time=2)
        self.say("A maps it to an ellipse. Some directions get stretched more than others.")

        smax, smin = n["s"]
        u = n["u"]
        long_axis = Arrow(
            plane.c2p(0, 0),
            plane.c2p(smax * u[0, 0].item(), smax * u[1, 0].item()),
            buff=0,
            color=yellow,
            stroke_width=6,
        )
        short_axis = Arrow(
            plane.c2p(0, 0),
            plane.c2p(smin * u[0, 1].item(), smin * u[1, 1].item()),
            buff=0,
            color=blue,
            stroke_width=6,
            max_tip_length_to_length_ratio=0.35,
        )
        labels = (
            VGroup(
                self.mono(f"σmax = {fmt(smax)}", 22, yellow),
                self.mono(f"σmin = {fmt(smin)}", 22, blue),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.25)
            .move_to(RIGHT * 3.4 + UP * 0.3)
        )
        self.play(Create(long_axis), FadeIn(labels[0]))
        self.say(
            f"The longest semi-axis is σmax = {fmt(smax)}: the most A can stretch any unit vector."
        )
        self.play(Create(short_axis), FadeIn(labels[1]))
        self.say(f"The shortest is σmin = {fmt(smin)}: the most A can shrink one.")
        code = CodeLines(
            f"matrix_norm(A, ord=2)    # {fmt(n['norms']['2'])}",
            f"matrix_norm(A, ord=-2)   # {fmt(n['norms']['-2'])}",
            colors={0: yellow, 1: blue},
            font_size=21,
        ).next_to(labels, DOWN, buff=0.5)
        self.play(FadeIn(code))
        self.say("The 2-norm of a matrix is exactly that largest stretch: ‖A‖₂ = σmax.")
        self.mark_poster()
        self.say("ord=-2 gives the smallest stretch, σmin.")
        self.clear()

    # 3. The family.
    def norm_family(self) -> None:
        """Storyboard 3: spectral, Frobenius and nuclear from the same sigma."""
        n, t = self.n, self.theme
        yellow, blue = t.highlight_color, t.forward_color
        smax, smin = n["s"]
        unit = 2.2
        left = -4.3

        def bar(length: float, color: str, y: float, start: float = left) -> Rectangle:
            rect = Rectangle(width=length * unit, height=0.42, stroke_width=0)
            rect.set_fill(color, opacity=0.9)
            return rect.move_to([start + length * unit / 2, y, 0])

        rows = [
            ("ord=2      σmax", [(smax, yellow)], n["norms"]["2"]),
            ("ord='fro'  √(σ1² + σ2²)", [(n["norms"]["fro"], t.text_color)], n["norms"]["fro"]),
            ("ord='nuc'  σ1 + σ2", [(smax, yellow), (smin, blue)], n["norms"]["nuc"]),
        ]
        group = VGroup()
        for k, (name, parts, total) in enumerate(rows):
            y = 1.6 - 1.05 * k
            label = self.mono(name, 20).move_to([left, y + 0.45, 0], aligned_edge=LEFT)
            start = left
            pieces = VGroup()
            for length, color in parts:
                pieces.add(bar(length, color, y, start))
                start += length * unit
            value = self.mono(f"= {fmt(total)}", 22).next_to(pieces, RIGHT, buff=0.25)
            group.add(VGroup(label, pieces, value))
        self.play(FadeIn(group[0]))
        self.say("Different norms answer different questions, from the same two numbers.")
        self.play(FadeIn(group[1]))
        self.say("The Frobenius norm combines them like the sides of a right triangle.")
        self.say(f"Here it is {fmt(n['norms']['fro'])}.")
        entries = (
            self.mono(
                f"also √(sum of all aᵢⱼ²) = {fmt(n['norms']['entries'])}", 20, t.muted_text_color
            )
            .next_to(group[1][1], DOWN, buff=0.12)
            .align_to(group[1][1], LEFT)
        )
        self.play(FadeIn(entries))
        self.say("It is also the square root of the sum of every squared entry. Easy to compute.")
        self.play(entries.animate.set_opacity(0), FadeIn(group[2]))
        self.say(f"The nuclear norm adds them: {fmt(n['norms']['nuc'])}.")
        self.say("It is used to push matrices toward low rank.")
        more = CodeLines(
            f"ord=1     largest column sum of |aᵢⱼ|    # {fmt(n['norms']['1'])}",
            f"ord=inf   largest row sum of |aᵢⱼ|       # {fmt(n['norms']['inf'])}",
            font_size=20,
        ).move_to(DOWN * 1.7)
        self.play(FadeIn(more))
        self.say(
            "ord=1 and ord=inf are cheap: no singular values needed, just column and row sums."
        )
        self.clear()

    def default_norm(self) -> None:
        """The misconception: matrix_norm's default is Frobenius."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.linalg.matrix_norm(A)            # {fmt(n['norms']['default'])}   Frobenius",
            f"torch.linalg.matrix_norm(A, ord=2)     # {fmt(n['norms']['2'])}   largest stretch",
            colors={0: t.error_color},
            font_size=22,
        ).move_to(UP * 1.2)
        eye = CodeLines(
            "I = torch.eye(100)",
            f"torch.linalg.matrix_norm(I)            # {fmt(n['eye_default'])}",
            f"torch.linalg.matrix_norm(I, ord=2)     # {fmt(n['eye_two'])}",
            colors={1: t.error_color, 2: t.highlight_color},
            font_size=22,
        ).next_to(rows, DOWN, buff=0.6, aligned_edge=LEFT)
        self.play(FadeIn(rows))
        self.say("A common mistake: thinking matrix_norm(A) is the 2-norm.")
        self.say("With no ord it is Frobenius.")
        self.say(f"That is {fmt(n['norms']['default'])} here, not {fmt(n['norms']['2'])}.")
        self.play(FadeIn(eye))
        self.say("The identity shows the gap. It stretches nothing: its 2-norm is 1.")
        self.say(f"But its Frobenius norm is {fmt(n['eye_default'])}.")
        self.say("Ask for ord=2 when you mean the largest stretch.")
        self.clear()

    # 4. The error disc.
    def error_disc(self) -> None:
        """Storyboard 4: a disc around b pulled back through A⁻¹."""
        n, t = self.n, self.theme
        yellow, red = t.highlight_color, t.error_color
        left = self.plane(LEFT * 3.5 + UP * 0.15, half=2.2, unit=0.85)
        right = self.plane(RIGHT * 3.5 + UP * 0.15, half=2.2, unit=0.85)
        names = VGroup(
            self.mono("x space", 20, t.muted_text_color).next_to(left, UP, buff=0.1),
            self.mono("b space", 20, t.muted_text_color).next_to(right, UP, buff=0.1),
        )
        self.play(Create(left), Create(right), FadeIn(names))
        b, x = n["b"], n["x"]
        b_dot = Dot(right.c2p(*b), color=t.text_color)
        b_tag = self.mono("b", 22).next_to(b_dot, UP + RIGHT, buff=0.05)
        disc = self.ellipse(
            right, torch.eye(2, dtype=torch.float64), center=b, radius=RADIUS, color=red
        )
        self.play(FadeIn(b_dot), FadeIn(b_tag), Create(disc))
        self.say(
            "Now solve A x = b. Suppose b is not exact: the truth is somewhere in this small disc."
        )
        self.say(f"The disc's radius is {fmt(RADIUS)}, and b is {fmt(B_LENGTH)} long.")
        self.say(f"That is a relative error of {fmt(n['rel_in'])}.")

        x_dot = Dot(left.c2p(*x), color=t.text_color)
        x_tag = self.mono("x", 22).next_to(x_dot, UP + LEFT, buff=0.05)
        bend = CurvedArrow(
            right.c2p(-1.6, 1.7), left.c2p(1.6, 1.7), angle=0.6, color=t.stroke_color
        )
        a_inv = self.mono("A⁻¹", 22).next_to(bend, UP, buff=0.05)
        back = self.ellipse(left, n["a_inv"], center=x, radius=RADIUS, color=red)
        self.play(Create(bend), FadeIn(a_inv))
        self.play(FadeIn(x_dot), FadeIn(x_tag), Create(back), run_time=2)
        self.say("Every b in the disc gives some x. Together they fill a long thin ellipse.")
        self.say(
            f"Its axes are r/σmin and r/σmax, so its length over its width is κ = {fmt(n['cond'])}."
        )
        readout = CodeLines(
            f"relative error in b    {fmt(n['rel_in'])}",
            f"relative error in x    {fmt(n['rel_out'])}",
            f"grew by {fmt(n['growth'])}  =  κ = σmax / σmin = {fmt(n['cond'])}",
            colors={1: red, 2: yellow},
            font_size=20,
        ).to_edge(DOWN, buff=1.15)
        self.play(FadeIn(readout))
        self.say("Push b in the worst direction and solve with torch.linalg.solve.")
        self.say(f"The relative error goes from {fmt(n['rel_in'])} to {fmt(n['rel_out'])}.")
        self.say(f"That is {fmt(n['growth'])} times bigger: exactly κ.")
        self.say("κ is the worst-case factor by which a solve can grow a relative error.")
        self.clear()

    # 5. Near singular.
    def near_singular(self) -> None:
        """Storyboard 5: the ellipse flattens as κ explodes."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        plane = self.plane(LEFT * 3.4 + DOWN * 0.35, half=2.6, unit=0.95)
        self.play(Create(plane))
        rows = VGroup(self.mono("t        σmin        κ", 20))
        family = n["family"]
        shape = self.ellipse(plane, squeezed(family[0]["t"]))
        self.play(Create(shape))
        self.say("A_t = [[1, 1], [1, 1 + t]]. As t shrinks, its two columns point the same way.")
        for k, row in enumerate(family):
            line = self.mono(
                f"{fmt(row['t']):<8} {fmt(row['smin']):<11} {fmt(row['cond'])}",
                20,
                yellow if k else t.text_color,
            )
            rows.add(line)
            rows.arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to(RIGHT * 3.4 + UP * 0.6)
            if k:
                self.play(
                    Transform(shape, self.ellipse(plane, squeezed(row["t"]))),
                    FadeIn(line),
                    run_time=1.3,
                )
            else:
                self.play(FadeIn(rows[0]), FadeIn(line))
        self.say("Each step makes σmin ten times smaller. The ellipse flattens toward a line.")
        self.say(f"κ climbs from {fmt(family[0]['cond'])} to {fmt(family[-1]['cond'])}.")
        rule = self.mono("you lose about log10(κ) digits", 22, t.highlight_color).next_to(
            rows, DOWN, buff=0.5
        )
        self.play(FadeIn(rule))
        self.say("A rule of thumb: a solve loses about log10 κ digits of accuracy.")
        self.say("float32 keeps about 7 digits. At κ near 1e7, nothing trustworthy is left.")
        # Whether the smallest singular value rounds to exactly 0 depends on the
        # CPU and its BLAS, so the film says what this machine computed.
        finite = math.isfinite(n["singular_cond"])
        shown = fmt(n["singular_cond"]) if finite else "inf"
        note = ", not inf" if finite else ""
        edge = self.mono(f"t = 0:  cond(A) = {shown}{note}", 20, t.error_color).next_to(
            rule, DOWN, buff=0.4
        )
        self.play(FadeIn(edge))
        self.say("At t = 0 the matrix is singular, and in theory κ is infinite.")
        if finite:
            self.say(f"PyTorch prints {shown}.")
            self.say(f"σmin came out as {fmt(n['singular_smin'])} after rounding, not 0.")
        else:
            self.say("PyTorch prints inf: σmin came out as exactly 0.")
            self.say("On other machines rounding leaves a tiny σmin, and κ near 1e16.")
        self.clear()

    def deep_learning(self) -> None:
        """Deep-learning use: spectral normalisation, and conditioning."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "layer = spectral_norm(nn.Linear(8, 8))",
            f"before: matrix_norm(W, ord=2)    # {fmt(n['spectral_before'])}",
            f"after:  matrix_norm(W, ord=2)    # {fmt(n['spectral_after'])}",
            colors={2: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.6)
        self.play(FadeIn(rows))
        self.say(
            "Spectral normalisation divides a weight by its largest stretch, so ‖W‖₂ becomes 1."
        )
        self.say(
            "Then no layer can stretch its input by more than 1. GAN critics use it to stay smooth."
        )
        self.say("Conditioning matters in training too.")
        self.say("A badly conditioned loss surface is slow to descend.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("‖A‖₂ = σmax: the longest stretch of the unit circle", 26),
            self.words("Frobenius √Σσ², nuclear Σσ; ord=1 and inf use column and row sums", 26),
            self.words("matrix_norm(A) with no ord is Frobenius, not the 2-norm", 26),
            self.words("κ = σmax / σmin: how much a solve can grow a relative error", 26),
            self.words(
                "near-singular means huge κ: lose about log10 κ digits",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Size is the longest stretch. Sensitivity is longest over shortest.")
        self.wait(1)
