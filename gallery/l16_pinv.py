"""L.16 Pseudoinverse and least squares.

Goal: when Ax = b has no exact solution, least squares finds the x that
makes ||Ax - b|| smallest. As a picture: b is projected straight down onto
the plane of A's columns, and the residual left over is perpendicular to
that plane. The pseudoinverse A⁺ gives that x, and when there are many, the
shortest one.

Misunderstanding it corrects: that solving the normal equations
A^T A x = A^T b is the way to compute it. Forming A^T A squares the
condition number. On a polynomial fit, the normal equations lose about five
more digits than torch.linalg.lstsq, which works on A itself.

Steps: six points and a line, with each squared residual drawn as a square;
two poor lines, then the best one from lstsq; the same problem in 3-D, as b
projected onto a plane; the residual perpendicular to it, and the normal
equations; the misconception; a matrix with dependent columns, where pinv
picks the shortest of many answers; a tiny singular value, which pinv must
drop instead of inverting; a linear readout fitted in one call.

Design choices: data points are white, the line blue, and residuals and
their squares vermilion. In 3-D the plane of A's columns is blue, b white,
its projection yellow, and the residual a dashed vermilion line.

Limits: the 3-D picture shows one 3 x 2 problem. The drivers of lstsq
(gels, gelsy, gelsd, gelss) and their trade-offs are not compared.

Sources: PyTorch docs for ``torch.linalg.lstsq`` and
``torch.linalg.pinv``; Strang, Introduction to Linear Algebra, chapter 4;
Trefethen and Bau, Numerical Linear Algebra, lectures 11 and 18.
Encyclopedia entry L.16.

Render it with:

    manim -qm gallery/l16_pinv.py PinvFilm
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
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    NumberPlane,
    Polygon,
    Square,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, TextAxes, get_theme
from manim_torch.core.format import fmt

XS = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
YS = [1.9, 2.6, 4.6, 4.5, 6.4, 6.6]
GUESSES = [(0.3, 4.0), (1.6, 0.0)]
COLUMNS = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
B_POINT = [1.0, 3.0, 2.0]
POLY_POINTS = 50
POLY_DEGREE = 10
REPEATED = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
REPEATED_B = [1.0, 2.0, 3.0]
NUDGE = 1e-10
RTOL = 1e-8
SEED = 0

# Chosen so the residual, which points along the plane's normal, runs across
# the screen, while b and its projection both still look long.
AZIMUTH, ELEVATION = math.radians(140), math.radians(40)
ORIGIN3 = np.array([0.2, -0.6, 0.0])  # where the 3-D origin sits on screen
SCALE = 1.25


def at(p: Any) -> np.ndarray:
    """A 3-D point (x, y, z) on screen, in a fixed slanted view."""
    x, y, z = (float(c) for c in p)
    ca, sa = math.cos(AZIMUTH), math.sin(AZIMUTH)
    ce, se = math.cos(ELEVATION), math.sin(ELEVATION)
    across = x * ca - y * sa
    depth = x * sa + y * ca
    up = z * ce + depth * se
    return ORIGIN3 + SCALE * np.array([across, up, 0.0])


def l16_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    dt = torch.float64
    xs, ys = torch.tensor(XS, dtype=dt), torch.tensor(YS, dtype=dt)
    design = torch.stack([xs, torch.ones_like(xs)], dim=1)
    fit = torch.linalg.lstsq(design, ys[:, None]).solution.squeeze()

    def sse(slope: float, intercept: float) -> float:
        return ((ys - (slope * xs + intercept)) ** 2).sum().item()

    cols = torch.tensor(COLUMNS, dtype=dt)
    b = torch.tensor(B_POINT, dtype=dt)
    x3 = torch.linalg.lstsq(cols, b[:, None]).solution.squeeze()
    proj = cols @ x3
    resid = b - proj

    t = torch.linspace(0, 1, POLY_POINTS, dtype=dt)
    v = torch.stack([t**k for k in range(POLY_DEGREE + 1)], dim=1)
    truth = torch.ones(POLY_DEGREE + 1, dtype=dt)
    y = v @ truth
    by_normal = torch.linalg.solve(v.T @ v, v.T @ y)
    by_lstsq = torch.linalg.lstsq(v, y[:, None]).solution.squeeze()

    rep = torch.tensor(REPEATED, dtype=dt)
    rep_b = torch.tensor(REPEATED_B, dtype=dt)
    nudged = rep.clone()
    nudged[1, 1] += NUDGE

    g = torch.Generator().manual_seed(SEED)
    feats = torch.randn(500, 16, generator=g)
    target = feats @ torch.randn(16, 1, generator=g) + 0.1 * torch.randn(500, 1, generator=g)
    readout = torch.linalg.lstsq(feats, target).solution
    layer = torch.nn.Linear(16, 1, bias=False)
    torch.nn.init.zeros_(layer.weight)
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    gd = {}
    for k in range(1, 301):
        opt.zero_grad()
        loss = ((layer(feats) - target) ** 2).mean()
        loss.backward()
        opt.step()
        if k in (10, 50, 300):
            gd[k] = (layer.weight.detach().T - readout).norm().item()
    return {
        "fit": fit.tolist(),
        "best_sse": sse(*fit.tolist()),
        "guess_sse": [sse(m, c) for m, c in GUESSES],
        "cols": cols,
        "x3": x3.tolist(),
        "proj": proj.tolist(),
        "resid": resid.tolist(),
        # Rounded to 12 decimals: A^T r and the second singular value of R are
        # exactly 0 in theory, and come out as 1e-16 dust.
        "at_r": ((cols.T @ resid).round(decimals=12) + 0.0).tolist(),
        "normal_x": torch.linalg.solve(cols.T @ cols, cols.T @ b).tolist(),
        "cond": torch.linalg.cond(v).item(),
        "cond_normal": torch.linalg.cond(v.T @ v).item(),
        "err_normal": (by_normal - truth).norm().item(),
        "err_lstsq": (by_lstsq - truth).norm().item(),
        "rep_sigma": (torch.linalg.svdvals(rep).round(decimals=12) + 0.0).tolist(),
        "rep_pinv": (torch.linalg.pinv(rep) @ rep_b).tolist(),
        "rep_lstsq": torch.linalg.lstsq(rep, rep_b[:, None]).solution.squeeze().tolist(),
        "nudged_sigma": torch.linalg.svdvals(nudged).tolist(),
        "nudged_pinv": (torch.linalg.pinv(nudged) @ rep_b).tolist(),
        "nudged_rtol": (torch.linalg.pinv(nudged, rtol=RTOL) @ rep_b).tolist(),
        "readout_mse": ((feats @ readout - target) ** 2).mean().item(),
        "gd_gap": gd,
    }


def vec(values: list[float]) -> str:
    """A vector as (a, b, ...), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in values) + ")"


class PinvFilm(Film):
    """The L.16 film: the closest answer, and the shortest one."""

    film_id = "l16_pinv"
    title = "L.16  Pseudoinverse and least squares"

    def construct(self) -> None:
        """Play the film."""
        self.n = l16_numbers()
        self.theme = get_theme()
        self.promise()
        self.squares()
        self.projection()
        self.normal_equations()
        self.many_answers()
        self.tiny_sigma()
        self.readout()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def readout_lines(self, lines: list[tuple[str, str | None]], at_: Any) -> VGroup:
        """A few lines of monospace text, left-aligned, centred at at_."""
        return (
            VGroup(*(self.mono(text, 22, color) for text, color in lines))
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(at_)
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("No exact answer? Find the closest one.", 30),
            self.words(
                "Least squares is a projection, and pinv finds it.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Fitting a line, a linear readout, a regression: all the same problem.")
        self.play(FadeOut(lines))

    # 1 and 2. Squares.
    def squares(self) -> None:
        """Storyboard 1 and 2: residual squares shrink to the best line."""
        n, t = self.n, self.theme
        blue, red = t.forward_color, t.error_color
        axes = TextAxes(
            (0, 6),
            (0, 8),
            x_labels=[1, 2, 3, 4, 5, 6],
            y_labels=[2, 4, 6, 8],
            x_length=6.6,
            y_length=4.8,
        ).move_to(LEFT * 2.6 + DOWN * 0.2)
        dots = VGroup(*(Dot(axes.c2p(x, y), radius=0.07) for x, y in zip(XS, YS, strict=True)))
        self.play(Create(axes), FadeIn(dots))
        self.say("Six points, nearly on a line. No single line goes through all of them.")
        slope, cut = ValueTracker(GUESSES[0][0]), ValueTracker(GUESSES[0][1])
        unit = axes.c2p(0, 1)[1] - axes.c2p(0, 0)[1]

        def drawing() -> VGroup:
            m, c = slope.get_value(), cut.get_value()
            line = Line(axes.c2p(0, c), axes.c2p(6, 6 * m + c), color=blue, stroke_width=4)
            parts = VGroup(line)
            for x, y in zip(XS, YS, strict=True):
                fit_y = m * x + c
                top, foot = axes.c2p(x, y), axes.c2p(x, fit_y)
                parts.add(Line(top, foot, color=red, stroke_width=3))
                side = abs(y - fit_y) * unit
                if side > 0.02:
                    box = Square(side_length=side, stroke_width=1.5, color=red)
                    box.set_fill(red, opacity=0.2)
                    box.move_to((top + foot) / 2 + RIGHT * side / 2)
                    parts.add(box)
            return parts

        def total() -> VGroup:
            ys = [slope.get_value() * x + cut.get_value() for x in XS]
            s = sum((y - f) ** 2 for y, f in zip(YS, ys, strict=True))
            return self.readout_lines(
                [
                    (f"slope      {slope.get_value():.2f}", None),
                    (f"intercept  {cut.get_value():.2f}", None),
                    (f"sum of squares  {s:.2f}", red),
                ],
                RIGHT * 4.2 + UP * 0.8,
            )

        picture = always_redraw(drawing)
        board = always_redraw(total)
        self.add(picture, board)
        self.say(
            "Try a line. Each red segment is a miss; each square has the miss squared as its area."
        )
        self.say(f"The total area is {fmt(n['guess_sse'][0])}. Least squares makes it smallest.")
        self.play(
            slope.animate.set_value(GUESSES[1][0]), cut.animate.set_value(GUESSES[1][1]), run_time=2
        )
        self.say(f"A steeper line: {fmt(n['guess_sse'][1])}. Better, still not the best.")
        m, c = n["fit"]
        best = n["best_sse"]
        self.play(slope.animate.set_value(m), cut.animate.set_value(c), run_time=2.5)
        self.remove(board)
        final = self.readout_lines(
            [
                (f"slope      {fmt(m)}", None),
                (f"intercept  {fmt(c)}", None),
                (f"sum of squares  {fmt(n['best_sse'])}", red),
            ],
            RIGHT * 4.2 + UP * 0.8,
        )
        self.add(final)
        code = self.mono("torch.linalg.lstsq(A, y)", 22, t.highlight_color).next_to(
            final, DOWN, buff=0.5
        )
        self.play(FadeIn(code))
        self.say(
            f"torch.linalg.lstsq finds the best line at once: the squares shrink to {fmt(best)}."
        )
        self.clear()

    # 3 and 4. The projection.
    def projection(self) -> None:
        """Storyboard 3 and 4: b projected onto the plane of A's columns."""
        n, t = self.n, self.theme
        blue, yellow, red = t.forward_color, t.highlight_color, t.error_color
        o = at((0, 0, 0))
        axes = Dot(o, radius=0.06, color=t.muted_text_color)
        a1, a2 = [c[0] for c in COLUMNS], [c[1] for c in COLUMNS]

        def mix(s: float, u: float) -> list[float]:
            return [s * p + u * q for p, q in zip(a1, a2, strict=True)]

        plane = Polygon(
            *(at(mix(s, u)) for s, u in ((-0.3, -0.3), (2.0, -0.3), (2.0, 1.0), (-0.3, 1.0))),
            stroke_width=1,
            color=blue,
        ).set_fill(blue, opacity=0.15)
        cols = VGroup(
            Arrow(o, at(a1), buff=0, color=blue, stroke_width=5),
            Arrow(o, at(a2), buff=0, color=blue, stroke_width=5),
        )
        a = VGroup(self.mono("A =", 24), BracketMatrix(n["cols"], font_size=24)).arrange(
            RIGHT, buff=0.2
        )
        a.move_to(RIGHT * 4.3 + UP * 1.8)
        self.play(Create(axes), FadeIn(a))
        self.say("Now fit a line to three points: (0, 1), (1, 3) and (2, 2).")
        self.say("A has a column of ones for the intercept, and the x values for the slope.")
        self.play(Create(cols), FadeIn(plane))
        self.say("Every A x mixes these two columns, so every A x lies on this blue plane.")
        b_arrow = Arrow(o, at(B_POINT), buff=0, color=t.text_color, stroke_width=5)
        b_tag = self.mono(f"b = {vec(B_POINT)}", 22).next_to(at(B_POINT), LEFT, buff=0.15)
        self.play(Create(b_arrow), FadeIn(b_tag))
        self.say("b holds the three y values. It points off the plane: no line hits all three.")
        p = n["proj"]
        drop = DashedLine(at(B_POINT), at(p), color=red, stroke_width=4)
        p_arrow = Arrow(o, at(p), buff=0, color=yellow, stroke_width=6)
        p_tag = self.mono(f"A x* = {vec(p)}", 22, yellow).next_to(at(p), LEFT, buff=0.15)
        self.play(Create(drop))
        self.play(Create(p_arrow), FadeIn(p_tag))
        self.say(
            "Drop straight down from b onto the plane. The foot is the closest point we can reach."
        )
        board = self.readout_lines(
            [
                (f"x* = {vec(n['x3'])}", yellow),
                (f"r = b - A x* = {vec(n['resid'])}", red),
                (f"Aᵀ r = {vec(n['at_r'])}", None),
            ],
            RIGHT * 4.0 + DOWN * 0.4,
        )
        self.play(FadeIn(board[0]))
        self.say(f"x* = {vec(n['x3'])}: intercept {fmt(n['x3'][0])}, slope {fmt(n['x3'][1])}.")
        self.mark_poster()
        self.play(FadeIn(board[1:]))
        self.say("The leftover, r, is perpendicular to the plane: Aᵀ r is zero.")
        normal = self.mono("so  AᵀA x* = Aᵀ b", 24, t.highlight_color).next_to(
            board, DOWN, buff=0.45
        )
        self.play(FadeIn(normal))
        self.say("Write that out and you get the normal equations: AᵀA x* = Aᵀ b.")
        self.clear()

    def normal_equations(self) -> None:
        """The misconception: solving the normal equations directly."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"V = {POLY_POINTS} x {POLY_DEGREE + 1} polynomial features on [0, 1]",
            f"κ(V) = {fmt(n['cond'])}        κ(VᵀV) = {fmt(n['cond_normal'])}",
            f"torch.linalg.solve(V.T @ V, V.T @ y)   # error {fmt(n['err_normal'])}",
            f"torch.linalg.lstsq(V, y)               # error {fmt(n['err_lstsq'])}",
            colors={2: t.error_color, 3: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say(
            "A common belief: least squares means forming AᵀA and solving the normal equations."
        )
        self.play(FadeIn(rows[1]))
        self.say("But forming VᵀV squares the condition number (L.07).")
        self.play(FadeIn(rows[2:]))
        ratio = n["err_normal"] / n["err_lstsq"]
        self.say(f"The normal equations come out {fmt(ratio)} times less accurate here.")
        self.say("lstsq works on V itself, with QR or the SVD. Right equations, wrong route.")
        self.clear()

    # 5. Many answers, and a tiny singular value.
    def many_answers(self) -> None:
        """Edge case: dependent columns, so many x fit equally well."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        plane = NumberPlane(
            x_range=[-1, 3, 1],
            y_range=[-1, 3, 1],
            x_length=4.4,
            y_length=4.4,
            background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.22},
            axis_config={"stroke_color": t.stroke_color, "stroke_opacity": 0.55},
        ).move_to(LEFT * 4.0 + DOWN * 0.3)
        line = Line(plane.c2p(-1, 3), plane.c2p(3, -1), color=t.forward_color, stroke_width=4)
        best = n["rep_pinv"]
        dot = Dot(plane.c2p(*best), color=yellow, radius=0.09)
        reach = DashedLine(plane.c2p(0, 0), plane.c2p(*best), color=yellow)
        rows = CodeLines(
            "R = [[1, 1], [1, 1], [1, 1]]      b = (1, 2, 3)",
            f"svdvals(R) = {vec(n['rep_sigma'])}",
            "# every x with x1 + x2 = 2 fits equally well",
            f"torch.linalg.pinv(R) @ b = {vec(best)}",
            colors={3: yellow},
            font_size=20,
        ).move_to(RIGHT * 2.3 + UP * 0.6)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: R's two columns are the same, so one singular value is 0.")
        self.play(Create(plane), Create(line), FadeIn(rows[2]))
        self.say("Then many x fit equally well: every point on the blue line, x1 + x2 = 2.")
        self.play(FadeIn(dot), Create(reach), FadeIn(rows[3]))
        self.say(f"pinv picks the shortest one, {vec(best)}: the point on the line closest to 0.")
        self.clear()

    def tiny_sigma(self) -> None:
        """Storyboard 5: pinv drops a tiny singular value instead of inverting it."""
        n, t = self.n, self.theme
        sig = n["nudged_sigma"]
        rows = CodeLines(
            f"R[1, 1] += {fmt(NUDGE)}",
            f"svdvals = {vec(sig)}",
            f"1 / σ   = {vec([1 / s for s in sig])}",
            f"torch.linalg.pinv(R) @ b            = {vec(n['nudged_pinv'])}",
            f"torch.linalg.pinv(R, rtol={fmt(RTOL)}) @ b = {vec(n['nudged_rtol'])}",
            colors={2: t.error_color, 3: t.error_color, 4: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(f"Nudge one entry by {fmt(NUDGE)}. Now the small singular value is tiny, not 0.")
        self.say("pinv builds A⁺ from the SVD (L.15): it inverts each σ.")
        self.play(FadeIn(rows[2:4]))
        self.say("Inverting a tiny σ gives a huge number, and a huge, meaningless answer.")
        self.play(FadeIn(rows[4]))
        self.say(f"rtol tells pinv to treat any σ below {fmt(RTOL)} of the largest as 0.")
        self.say("It drops it instead of inverting it, and the sensible answer comes back.")
        self.clear()

    def readout(self) -> None:
        """A deep-learning use: a linear readout in one call."""
        n, t = self.n, self.theme
        gap = n["gd_gap"]
        rows = CodeLines(
            "features: 500 x 16 from a frozen network    targets: 500 x 1",
            "W = torch.linalg.lstsq(features, targets).solution",
            f"# mean squared error {fmt(n['readout_mse'])}",
            "# the same layer trained with SGD, from zero:",
            f"# distance to W after 10 steps:  {fmt(gap[10])}",
            f"#                after 50 steps:  {fmt(gap[50])}",
            f"#                after 300 steps: {fmt(gap[300])}",
            colors={1: t.highlight_color, 6: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("In deep learning: fitting a linear layer on frozen features is least squares.")
        self.play(FadeIn(rows[3:]))
        self.say("Gradient descent on the mean squared error heads to the same weights.")
        self.say("lstsq gets there in one call. Handy for probes and for checking a training loop.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("least squares makes the sum of squared misses smallest", 26),
            self.words("A x* is b projected onto the plane of A's columns", 26),
            self.words("the residual is perpendicular: Aᵀ(b - A x*) = 0", 26),
            self.words("pinv: the shortest answer; tiny σ dropped with rtol", 26),
            self.words(
                "use lstsq, not the normal equations: AᵀA squares κ",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("When there is no exact answer, take the closest, and the shortest.")
        self.wait(1)
