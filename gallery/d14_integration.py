"""D.14 Numerical integration.

Goal: torch.trapezoid adds up trapezoids under sampled points, each one
(yᵢ + yᵢ₊₁) · Δx / 2. For ∫ sin x over [0, π] = 2, four trapezoids give
1.896, and every doubling of n cuts the error by about four, because the
error is -(b - a) h² f″(ξ) / 12. cumulative_trapezoid keeps the running
sum, the integral's version of cumsum, and both are differentiable in y.

Misunderstanding it corrects: that doubling the number of points halves the
error. It quarters it: the error goes with h², not h. A second one, shown
as the edge case: that trapezoids always come in low. They do under sin x,
which bends down; under eˣ, which bends up, every trapezoid overshoots.

Steps: sin x on [0, π]; four trapezoids and their area; the same area
worked out by hand as h (y₀/2 + y₁ + y₂ + y₃ + y₄/2); n doubled four times,
with the error and the ratio between errors; Simpson's rule on the same
five points; the running integral traced beside 1 - cos x; sin x against
eˣ with two trapezoids each; forgetting x, uneven spacing, and a batch of
curves along dim; the code, the gradient weights h/2, h, …, h/2, and
ROC-AUC as a trapezoid sum; checking a probability density and its
variance.

Design choices: the curve is blue, the trapezoids are shaded yellow while
they are the focus, and the error is vermilion. The running integral is
drawn in its own axes beside the curve, so the area on the left and the
height on the right grow together.

Sources: PyTorch docs for ``torch.trapezoid`` and
``torch.cumulative_trapezoid``; the trapezoid-rule error term from any
numerical analysis text (e.g. Burden and Faires, Numerical Analysis, 4.3
and 4.4). Encyclopedia entry D.14, https://deepmanim.org/concepts/d14.

Render it with:

    manim -qm gallery/d14_integration.py IntegrationFilm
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
    Axes,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Polygon,
    Text,
    Transform,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

DOUBLINGS = [4, 8, 16, 32, 64]
RUNNING = 32
CODE_POINTS = 101
SEED = 0
LABELS = [0, 0, 0, 0, 1, 1, 1, 1, 0, 1]


def area(fn: Any, a: float, b: float, n: int) -> float:
    """torch.trapezoid of fn on n equal pieces of [a, b], in float64."""
    x = torch.linspace(a, b, n + 1, dtype=torch.float64)
    return torch.trapezoid(fn(x), x).item()


def d14_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    areas = [area(torch.sin, 0.0, math.pi, n) for n in DOUBLINGS]
    errors = [2.0 - a for a in areas]
    ratios = [errors[k] / errors[k + 1] for k in range(len(errors) - 1)]
    x = torch.linspace(0, math.pi, RUNNING + 1, dtype=torch.float64)
    running = torch.cumulative_trapezoid(torch.sin(x), x)

    xc = torch.linspace(0, math.pi, CODE_POINTS)
    code_area = torch.trapezoid(torch.sin(xc), xc).item()
    y = torch.sin(torch.linspace(0, math.pi, 5)).requires_grad_()
    torch.trapezoid(y, torch.linspace(0, math.pi, 5)).backward()
    assert y.grad is not None

    x5 = torch.linspace(0, math.pi, 5, dtype=torch.float64)
    y5 = torch.sin(x5)
    h = math.pi / 4
    inner = (y5[0] / 2 + y5[1:-1].sum() + y5[-1] / 2).item()
    simpson = (h / 3) * (y5[0] + 4 * y5[1] + 2 * y5[2] + 4 * y5[3] + y5[4]).item()
    uneven = torch.tensor([0.0, 0.5, 1.5, 2.5, math.pi], dtype=torch.float64)
    batch = torch.stack([a * y5 for a in (1.0, 2.0, 3.0)])
    g = torch.linspace(-5, 5, 201, dtype=torch.float64)
    density = torch.exp(-(g**2) / 2) / math.sqrt(2 * math.pi)
    torch.manual_seed(SEED)
    labels = torch.tensor(LABELS)
    scores = torch.rand(len(LABELS)) + 0.4 * labels
    ranked = labels[scores.argsort(descending=True)]
    zero = torch.zeros(1)
    tpr = torch.cat([zero, ranked.cumsum(0) / ranked.sum()])
    fpr = torch.cat([zero, (1 - ranked).cumsum(0) / (1 - ranked).sum()])
    pos, neg = scores[labels == 1], scores[labels == 0]
    return {
        "y5": y5.tolist(),
        "inner_sum": inner,
        "by_hand": h * inner,
        "simpson": simpson,
        "no_x": torch.trapezoid(y5).item(),
        "with_dx": torch.trapezoid(y5, dx=h).item(),
        "uneven": torch.trapezoid(torch.sin(uneven), uneven).item(),
        "batch_areas": torch.trapezoid(batch, x5, dim=-1).tolist(),
        "density_total": torch.trapezoid(density, g).item(),
        "density_var": torch.trapezoid(g**2 * density, g).item(),
        "areas": areas,
        "errors": errors,
        "ratios": ratios,
        "running": running.tolist(),
        "exact_running": (1 - torch.cos(x[1:])).tolist(),
        "sin_two": area(torch.sin, 0.0, math.pi, 2),
        "exp_two": area(torch.exp, 0.0, 1.0, 2),
        "exp_exact": math.e - 1,
        "code_area": code_area,
        "weights": y.grad.tolist(),
        "auc": torch.trapezoid(tpr, fpr).item(),
        "rank_auc": (pos[:, None] > neg[None, :]).float().mean().item(),
    }


class IntegrationFilm(Film):
    """The D.14 film: trapezoids filling the area under a curve."""

    film_id = "d14_integration"
    title = "D.14  Numerical integration"

    def construct(self) -> None:
        """Play the film."""
        self.n = d14_numbers()
        self.theme = get_theme()
        self.promise()
        self.trapezoids()
        self.by_hand()
        self.doubling()
        self.simpson()
        self.running_integral()
        self.curvature()
        self.pitfalls()
        self.code_beat()
        self.density()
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

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def axes(self, x_end: float, y_end: float, width: float, height: float) -> Axes:
        """Plain axes with no numbers, so no LaTeX is needed."""
        t = self.theme
        return Axes(
            x_range=[0, x_end, x_end],
            y_range=[0, y_end, y_end],
            x_length=width,
            y_length=height,
            tips=False,
            axis_config={"color": t.stroke_color, "include_ticks": False},
        )

    def label(self, axes: Axes, xs: list[tuple[float, str]], ys: list[tuple[float, str]]) -> VGroup:
        """Tick labels as plain text."""
        labels = VGroup()
        for x, text in xs:
            labels.add(self.code(text, 16).next_to(axes.c2p(x, 0), DOWN, buff=0.12))
        for y, text in ys:
            labels.add(self.code(text, 16).next_to(axes.c2p(0, y), LEFT, buff=0.12))
        return labels

    def pieces(
        self, axes: Axes, fn: Any, a: float, b: float, n: int, count: int | None = None
    ) -> VGroup:
        """The first count of n trapezoids of fn on [a, b]."""
        t = self.theme
        xs = np.linspace(a, b, n + 1)
        shapes = VGroup()
        for k in range(n if count is None else count):
            x0, x1 = xs[k], xs[k + 1]
            corners = [axes.c2p(x0, 0), axes.c2p(x0, fn(x0)), axes.c2p(x1, fn(x1)), axes.c2p(x1, 0)]
            shape = Polygon(*corners, color=t.highlight_color, stroke_width=2)
            shapes.add(shape.set_fill(t.highlight_color, opacity=0.35))
        return shapes

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("An integral, as a sum of trapezoids.", 30),
            self.words(
                "Double the points and the error falls by four, not two.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("torch.trapezoid turns sampled points into an area.")
        self.say("You often have only samples: a measured signal, or a curve from a model.")
        self.say("We will compute one by hand, then see how fast the error shrinks.")
        self.play(FadeOut(lines))

    # 1 and 2. The curve and four trapezoids.
    def trapezoids(self) -> None:
        """Storyboard 1 and 2: sin x and four trapezoids."""
        n, t = self.n, self.theme
        axes = self.axes(math.pi, 1.2, 6.4, 3.8).move_to(LEFT * 2.8 + UP * 0.2)
        ticks = self.label(axes, [(0, "0"), (math.pi / 2, "π/2"), (math.pi, "π")], [(1, "1")])
        curve = axes.plot(np.sin, x_range=[0, math.pi], color=t.forward_color, stroke_width=4)
        self.play(Create(axes), FadeIn(ticks))
        self.play(Create(curve))
        self.say("sin x on [0, π]. The exact area under it is 2.")
        shapes = self.pieces(axes, np.sin, 0, math.pi, 4)
        self.play(FadeIn(shapes, lag_ratio=0.3))
        rule = self.code("(yᵢ + yᵢ₊₁) · Δx / 2", 24, t.highlight_color).move_to(
            RIGHT * 3.6 + UP * 1.6
        )
        self.play(FadeIn(rule))
        self.say("Sample 5 points and join them with straight lines. Each piece is a trapezoid.")
        readout = (
            VGroup(
                self.code(f"area  {fmt(n['areas'][0], 6)}", 24, t.highlight_color),
                self.code(f"error {fmt(n['errors'][0])}", 24, t.error_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .next_to(rule, DOWN, buff=0.6)
        )
        self.play(FadeIn(readout))
        self.say(
            f"Four trapezoids give {fmt(n['areas'][0], 6)}. The gaps under the curve are the error."
        )
        self.axes_, self.curve, self.shapes, self.ticks = axes, curve, shapes, ticks
        self.side = VGroup(rule, readout)

    def by_hand(self) -> None:
        """A worked example: the four trapezoids added by hand."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        ys = ", ".join(fmt(v + 0.0, 4) for v in n["y5"][:4]) + ", 0"
        self.play(FadeOut(self.side))
        rows = (
            VGroup(
                self.code(f"y = sin x = {ys}", 20),
                self.code("h = π/4 = 0.7854", 20),
                self.code("Add the trapezoids: each inner y is used twice.", 20),
                self.code("area = h (y₀/2 + y₁ + y₂ + y₃ + y₄/2)", 20, yellow),
                self.code(f"     = 0.7854 × {fmt(n['inner_sum'], 5)}", 20),
                self.code(f"     = {fmt(n['by_hand'], 6)}", 20, yellow),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.28)
            .move_to(RIGHT * 3.3 + UP * 0.4)
        )
        self.play(FadeIn(rows[:2]))
        self.say("Work it out by hand. Five heights, and a width h of π/4.")
        self.play(FadeIn(rows[2:4]))
        self.say("Neighbouring trapezoids share a side, so each inner height counts in full.")
        self.say("The two end heights count only half.")
        self.play(FadeIn(rows[4:]))
        self.say(f"0.7854 times {fmt(n['inner_sum'], 5)} is {fmt(n['by_hand'], 6)}, as before.")
        self.side = rows

    # 3. Doubling.
    def doubling(self) -> None:
        """Storyboard 3 and the misconception: the error falls by four."""
        n = self.n
        self.play(FadeOut(self.side))
        rows = VGroup(self.code("n     area      error     ratio", 20))
        for k, count in enumerate(DOUBLINGS):
            ratio = f"{fmt(n['ratios'][k - 1])}" if k else ""
            rows.add(
                self.code(
                    f"{count:<5} {fmt(n['areas'][k], 6):<9} {fmt(n['errors'][k]):<9} {ratio}", 20
                )
            )
        for k, row in enumerate(rows):
            row.move_to(RIGHT * 1.0 + UP * (1.8 - 0.5 * k), aligned_edge=LEFT)
        self.play(FadeIn(rows[:2]))
        self.say("A common guess: double the points and the error halves.")
        for k, count in enumerate(DOUBLINGS[1:], start=1):
            finer = self.pieces(self.axes_, np.sin, 0, math.pi, count)
            self.play(Transform(self.shapes, finer), FadeIn(rows[k + 1]), run_time=1.2)
            if k == 1:
                self.say(
                    f"Double to {count}: the error drops from {fmt(n['errors'][0])} "
                    f"to {fmt(n['errors'][1])}."
                )
        self.say("Each doubling divides the error by about 4. The error goes like h², not h.")
        self.say(
            f"From 4 to 64 pieces the error falls from {fmt(n['errors'][0])} to "
            f"{n['errors'][-1]:.4f}: about 16² = 256 times smaller, for 16 times the points."
        )
        self.mark_poster()
        self.say("That is the −(b − a) h² f″ / 12 term: halve h, quarter the error.")
        self.clear()

    def simpson(self) -> None:
        """A better rule on the same five points: Simpson's."""
        n, t = self.n, self.theme
        rows = (
            VGroup(
                self.code("Same five points, a different rule: Simpson's", 22),
                self.code("(h / 3) (y₀ + 4y₁ + 2y₂ + 4y₃ + y₄)", 22, t.highlight_color),
                self.code(
                    f"trapezoid {fmt(n['areas'][0], 6)}   error {fmt(n['errors'][0])}",
                    22,
                    t.error_color,
                ),
                self.code(
                    f"Simpson   {fmt(n['simpson'], 6)}   error {fmt(n['simpson'] - 2.0)}",
                    22,
                    t.highlight_color,
                ),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        self.play(FadeIn(rows[:2]))
        self.say("Trapezoids join the points with straight lines. Simpson's rule uses parabolas.")
        self.play(FadeIn(rows[2:]))
        self.say(
            f"On the very same five points its error is {fmt(n['simpson'] - 2.0)}, "
            "more than 20 times smaller."
        )
        self.say("PyTorch has no Simpson function, but it is one line of weights like these.")
        self.clear()

    # 4. The running integral.
    def running_integral(self) -> None:
        """Storyboard 4: cumulative_trapezoid beside 1 - cos x."""
        n, t = self.n, self.theme
        left = self.axes(math.pi, 1.2, 5.0, 3.0).move_to(LEFT * 3.4 + UP * 0.2)
        right = self.axes(math.pi, 2.2, 5.0, 3.0).move_to(RIGHT * 3.0 + UP * 0.2)
        ticks = VGroup(
            self.label(left, [(0, "0"), (math.pi, "π")], [(1, "1")]),
            self.label(right, [(0, "0"), (math.pi, "π")], [(1, "1"), (2, "2")]),
        )
        curve = left.plot(np.sin, x_range=[0, math.pi], color=t.forward_color, stroke_width=4)
        exact = right.plot(
            lambda x: 1 - math.cos(x),
            x_range=[0, math.pi],
            color=t.muted_text_color,
            stroke_width=2,
        )
        names = VGroup(
            self.code("sin x", 20, t.forward_color).next_to(left, UP, buff=0.2),
            self.code("cumulative_trapezoid   vs  1 − cos x", 20).next_to(right, UP, buff=0.2),
        )
        self.play(Create(left), Create(right), FadeIn(ticks), Create(curve), FadeIn(names))
        self.play(Create(exact))
        self.say("cumulative_trapezoid keeps the running total: the integral's version of cumsum.")
        k = ValueTracker(0)
        xs = np.linspace(0, math.pi, RUNNING + 1)
        filled = always_redraw(
            lambda: self.pieces(left, np.sin, 0, math.pi, RUNNING, int(k.get_value()))
        )
        dots = always_redraw(
            lambda: VGroup(
                *(
                    Dot(right.c2p(xs[i + 1], n["running"][i]), radius=0.04, color=t.highlight_color)
                    for i in range(int(k.get_value()))
                )
            )
        )
        self.add(filled, dots)
        self.play(k.animate.set_value(RUNNING), run_time=4)
        self.say(f"With {RUNNING} pieces, each dot is the area so far.")
        self.say("Each dot is the dot before it plus one more trapezoid, just like cumsum.")
        self.say("They trace 1 − cos x, the exact integral.")
        end = self.code(f"last value {fmt(n['running'][-1], 6)}", 20, t.highlight_color).next_to(
            right, DOWN, buff=0.4
        )
        self.play(FadeIn(end))
        self.say(f"The last dot is the whole area, {fmt(n['running'][-1], 6)}.")
        self.say("It is the same number torch.trapezoid gives.")
        self.clear()

    # Edge case: curvature sets the sign.
    def curvature(self) -> None:
        """Edge case: under sin x trapezoids fall short; under eˣ they overshoot."""
        n, t = self.n, self.theme
        left = self.axes(math.pi, 1.2, 4.6, 2.8).move_to(LEFT * 3.4 + UP * 0.6)
        right = self.axes(1.0, 3.0, 4.6, 2.8).move_to(RIGHT * 3.0 + UP * 0.6)
        ticks = VGroup(
            self.label(left, [(0, "0"), (math.pi, "π")], [(1, "1")]),
            self.label(right, [(0, "0"), (1, "1")], [(1, "1"), (2, "2")]),
        )
        sin_curve = left.plot(np.sin, x_range=[0, math.pi], color=t.forward_color, stroke_width=4)
        exp_curve = right.plot(np.exp, x_range=[0, 1], color=t.forward_color, stroke_width=4)
        self.play(Create(left), Create(right), FadeIn(ticks), Create(sin_curve), Create(exp_curve))
        self.play(
            FadeIn(self.pieces(left, np.sin, 0, math.pi, 2)),
            FadeIn(self.pieces(right, np.exp, 0, 1, 2)),
        )
        under = self.code(
            f"{fmt(n['sin_two'], 4)} < 2   bends down: too low", 20, t.error_color
        ).next_to(left, DOWN, buff=0.4)
        over = self.code(
            f"{fmt(n['exp_two'], 4)} > {fmt(n['exp_exact'], 4)}   bends up: too high",
            20,
            t.error_color,
        ).next_to(right, DOWN, buff=0.4)
        self.play(FadeIn(under), FadeIn(over))
        self.say("Trapezoids don't always come in low. The sign of the error follows f″.")
        self.say(
            "sin x bends down, so the chords cut under it. eˣ bends up, so every chord overshoots."
        )
        self.say(
            f"Two trapezoids under eˣ give {fmt(n['exp_two'], 4)} where the exact area is "
            f"{fmt(n['exp_exact'], 4)}: too high, by {fmt(n['exp_two'] - n['exp_exact'], 2)}."
        )
        self.clear()

    def pitfalls(self) -> None:
        """Forgetting x, uneven spacing, and a batch of curves."""
        n, t = self.n, self.theme
        areas = ", ".join(fmt(a, 4) for a in n["batch_areas"])
        rows = (
            VGroup(
                self.code(f"torch.trapezoid(y)          # {fmt(n['no_x'], 6)}   dx = 1", 21),
                self.code(
                    f"torch.trapezoid(y, dx=h)     # {fmt(n['with_dx'], 6)}", 21, t.highlight_color
                ),
                self.code("x = [0, 0.5, 1.5, 2.5, π]     # uneven spacing", 21),
                self.code(f"torch.trapezoid(sin(x), x)   # {fmt(n['uneven'], 6)}", 21),
                self.code("Y = stack([sin x, 2 sin x, 3 sin x])   # shape (3, 5)", 21),
                self.code(f"torch.trapezoid(Y, x, dim=-1)   # [{areas}]", 21, t.highlight_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.28)
            .move_to(UP * 0.4)
        )
        rows[0].set_color(t.error_color)
        self.play(FadeIn(rows[0]))
        self.say("Edge case: call trapezoid with y alone, and it assumes the points are 1 apart.")
        self.say(f"You get {fmt(n['no_x'], 6)}: the sum in brackets, not the area.")
        self.play(FadeIn(rows[1]))
        self.say("Pass x, or the spacing dx, and the width comes back in.")
        self.play(FadeIn(rows[2:4]))
        self.say(
            "With x, the points don't need to be evenly spaced. Each piece uses its own width."
        )
        self.say(
            f"Here {fmt(n['uneven'], 6)}: the wide pieces near the ends cut more off the curve."
        )
        self.play(FadeIn(rows[4:]))
        self.say("And dim integrates many curves at once: one area per row.")
        self.clear()

    # 5. Code.
    def code_beat(self) -> None:
        """Storyboard 5, the gradient, and ROC-AUC as the deep-learning use."""
        n, t = self.n, self.theme
        weights = ", ".join(fmt(w) for w in n["weights"])
        rows = (
            VGroup(
                self.code(f"x = torch.linspace(0, torch.pi, {CODE_POINTS})", 20),
                self.code(
                    f"torch.trapezoid(torch.sin(x), x)      # {fmt(n['code_area'], 6)}",
                    20,
                    t.highlight_color,
                ),
                self.code("y = torch.sin(torch.linspace(0, torch.pi, 5)).requires_grad_()", 20),
                self.code("torch.trapezoid(y, x5).backward();  y.grad", 20),
                self.code(f"# ({weights})   h/2, h, h, h, h/2", 20, t.gradient_color),
                self.code(
                    f"torch.trapezoid(tpr, fpr)    # ROC-AUC {fmt(n['auc'])}", 20, t.highlight_color
                ),
                self.code(f"fraction of (pos, neg) pairs ranked right  # {fmt(n['rank_auc'])}", 20),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.25)
            .move_to(UP * 0.4)
        )
        self.play(FadeIn(rows[:2]))
        self.say(
            f"In code: {CODE_POINTS} points give {fmt(n['code_area'], 6)}, against the exact 2."
        )
        self.play(FadeIn(rows[2:5]))
        self.say("It is differentiable in y. The gradient is each point's weight.")
        self.say("h/2 at the two ends, h for every point inside.")
        self.play(FadeIn(rows[5:]))
        self.say("A ROC curve plots true positives against false positives as the threshold drops.")
        self.say(
            f"ROC-AUC is the area under the ROC curve: a trapezoid sum. Here it is {fmt(n['auc'])}."
        )
        self.say("It equals the fraction of positive-negative pairs the model ranks correctly.")
        self.clear()

    def density(self) -> None:
        """A second use: checking a probability density."""
        n, t = self.n, self.theme
        rows = (
            VGroup(
                self.code("x = torch.linspace(-5, 5, 201)", 21),
                self.code("p = exp(-x² / 2) / √(2π)            # standard normal density", 21),
                self.code(f"torch.trapezoid(p, x)        # {fmt(n['density_total'], 6)}", 21),
                self.code(
                    f"torch.trapezoid(x**2 * p, x)  # {fmt(n['density_var'], 6)}   the variance",
                    21,
                ),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        rows[2].set_color(t.highlight_color)
        rows[3].set_color(t.highlight_color)
        self.play(FadeIn(rows[:2]))
        self.say("One more: a model often gives a density on a grid of points.")
        self.play(FadeIn(rows[2]))
        self.say(
            f"Integrate it, and a true density gives about 1: here {fmt(n['density_total'], 6)}."
        )
        self.play(FadeIn(rows[3]))
        self.say("The grid stops at ±5. The tails beyond hold almost nothing, so little is lost.")
        self.say("Weight it by x², and the same call gives the variance, about 1.")
        self.say("A quick check that a learned density is still a density.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("trapezoid sums (yᵢ + yᵢ₊₁) · Δx / 2 over the samples", 26),
            self.words("double n and the error falls by about 4: it goes like h²", 26),
            self.words("the sign of the error follows the curvature f″", 26),
            self.words("pass x or dx: without them, trapezoid assumes a spacing of 1", 26),
            self.words("cumulative_trapezoid is the running integral, like cumsum", 26),
            self.words(
                "both are differentiable in y; ROC-AUC is one of them",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Integrals from samples, with an error you can predict.")
        self.wait(1)
