"""D.01 The derivative and finite differences.

Goal: the derivative f'(x) is the slope of the line that best fits f near x,
the limit of the secant slope (f(x+h) - f(x)) / h as h goes to 0. A central
difference, (f(x+h) - f(x-h)) / 2h, gets there much faster. torch.gradient
uses these differences to estimate the derivative of sampled data. Shrinking
h is not free: past a point, rounding errors grow, so the error against h is
V-shaped. Autograd avoids the trade-off.

Misunderstanding it corrects: that a smaller h always gives a better
estimate. In float64 the forward difference is best near h = 1e-8 and gets
worse below it; at h = 1e-16 the estimate is 0.

Steps: sin x with the point x = 1; the secant for h = 1 and its slope; h
shrinking until the secant becomes the tangent, slope cos 1, which autograd
gives directly; the central secant, and a table of errors falling 10 and 100
times per step; 13 samples of sin and torch.gradient, worse at the two edges,
better with edge_order=2; the error of both differences against h, from 1 to
1e-16, on log scales: slopes 1 and 2 on the right, round-off on the left;
gradcheck, which compares autograd with central differences in float64.

Design choices: the error plot puts log10 h on the x-axis and log10 error on
the y-axis, so the orders of the methods are the slopes of straight lines.
h values that give an error of exactly 0 are left off the log plot.

Sources: PyTorch docs for ``torch.gradient`` (``spacing``, ``edge_order``,
the tuple it returns) and ``torch.autograd.gradcheck``. Encyclopedia entry
D.01.

Render it with:

    manim -qm gallery/d01_derivative.py DerivativeFilm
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
    Text,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

X0 = 1.0
FIRST_H = 1.0
TABLE_H = (1.0, 0.1, 0.01)
SAMPLES = (-1.0, 2.0, 13)  # start, end, count for torch.gradient
POWERS = torch.arange(0, 16.01, 0.25)  # h = 10^-power, for the error plot


def forward(x: float, h: float, dtype: torch.dtype = torch.float64) -> float:
    """(sin(x+h) - sin x) / h in PyTorch."""
    t = torch.tensor(x, dtype=dtype)
    return ((torch.sin(t + h) - torch.sin(t)) / h).item()


def central(x: float, h: float, dtype: torch.dtype = torch.float64) -> float:
    """(sin(x+h) - sin(x-h)) / 2h in PyTorch."""
    t = torch.tensor(x, dtype=dtype)
    return ((torch.sin(t + h) - torch.sin(t - h)) / (2 * h)).item()


def d01_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X0, dtype=torch.float64, requires_grad=True)
    torch.sin(x).backward()
    assert x.grad is not None
    exact = torch.cos(torch.tensor(X0, dtype=torch.float64)).item()

    start, end, count = SAMPLES
    xs = torch.linspace(start, end, int(count))
    ys = torch.sin(xs)
    (dy,) = torch.gradient(ys, spacing=(xs,))
    (dy2,) = torch.gradient(ys, spacing=(xs,), edge_order=2)
    err = (dy - torch.cos(xs)).abs()
    err2 = (dy2 - torch.cos(xs)).abs()

    hs = 10.0 ** -POWERS.double()
    xt = torch.tensor(X0, dtype=torch.float64)
    fwd_err = ((torch.sin(xt + hs) - torch.sin(xt)) / hs - exact).abs()
    cen_err = ((torch.sin(xt + hs) - torch.sin(xt - hs)) / (2 * hs) - exact).abs()

    def slope(errors: torch.Tensor) -> float:
        """Slope of log10 error against log10 h between h = 0.1 and h = 0.001."""
        i, j = int((POWERS == 1).nonzero()), int((POWERS == 3).nonzero())
        return ((errors[i].log10() - errors[j].log10()) / (POWERS[j] - POWERS[i])).item()

    best_f, best_c = int(fwd_err.argmin()), int(cen_err.argmin())
    f32 = [abs(central(X0, h, torch.float32) - exact) for h in (1e-1, 1e-2, 1e-3, 1e-4)]
    check = torch.rand(3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    return {
        "exact": exact,
        "autograd": x.grad.item(),
        "autograd_error": abs(x.grad.item() - exact),
        "first_slope": forward(X0, FIRST_H),
        "first_central": central(X0, FIRST_H),
        "table": [(h, abs(forward(X0, h) - exact), abs(central(X0, h) - exact)) for h in TABLE_H],
        "xs": xs,
        "dy": dy,
        "dy2": dy2,
        "edge_errors": (err[0].item(), err[-1].item()),
        "inside_error": err[1:-1].max().item(),
        "edge_errors_2": (err2[0].item(), err2[-1].item()),
        "fwd_err": fwd_err,
        "cen_err": cen_err,
        "fwd_slope": slope(fwd_err),
        "cen_slope": slope(cen_err),
        "best_forward": (hs[best_f].item(), fwd_err[best_f].item()),
        "best_central": (hs[best_c].item(), cen_err[best_c].item()),
        "tiny_h": forward(X0, 1e-16),
        "float32_central": min(f32),
        "gradcheck": bool(torch.autograd.gradcheck(torch.sin, (check.requires_grad_(),))),
    }


def sci(v: float) -> str:
    """A power of ten as 1e-8, a plain number otherwise."""
    p = math.log10(v)
    return f"1e{round(p)}" if abs(p - round(p)) < 1e-9 and v < 1 else fmt(v)


class DerivativeFilm(Film):
    """The D.01 film: secants turn into the tangent, and small h has a limit."""

    film_id = "d01_derivative"
    title = "D.01  The derivative and finite differences"

    def construct(self) -> None:
        """Play the film."""
        self.n = d01_numbers()
        self.theme = get_theme()
        self.promise()
        self.secant()
        self.central_difference()
        self.sampled()
        self.error_plot()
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
        return VGroup(*(self.code(line, size) for line in lines)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.25
        )

    def ticks(self, axes: Axes, xs: list[float], ys: list[float]) -> VGroup:
        """Tick labels as plain text, so no LaTeX is needed."""
        labels = VGroup()
        for x in xs:
            labels.add(self.code(fmt(x), 16).next_to(axes.c2p(x, 0), DOWN, buff=0.12))
        for y in ys:
            labels.add(self.code(fmt(y), 16).next_to(axes.c2p(0, y), LEFT, buff=0.12))
        return labels

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("The derivative is the slope of the line that best fits a curve.", 28),
            self.words(
                "Finite differences estimate it. Autograd computes it.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We shrink a secant into a tangent, then find out how small h can usefully get.")
        self.play(FadeOut(lines))

    def make_axes(self) -> Axes:
        """Axes for sin x."""
        t = self.theme
        return Axes(
            x_range=(-1, 4, 1),
            y_range=(-1.5, 1.5, 0.5),
            x_length=8,
            y_length=5,
            axis_config={"color": t.stroke_color},
        ).move_to(LEFT * 2.2 + DOWN * 0.3)

    # 1-3. Secant to tangent.
    def secant(self) -> None:
        """Storyboard 1 to 3: the secant for h = 1 shrinks into the tangent."""
        n, t = self.n, self.theme
        focus, grad = t.highlight_color, t.gradient_color
        axes = self.make_axes()
        self.axes = axes
        curve = axes.plot(np.sin, x_range=(-1, 4), color=t.forward_color)
        name = self.words("f(x) = sin x", 24, t.forward_color).move_to(axes.c2p(3.4, -1.1))
        point = Dot(axes.c2p(X0, math.sin(X0)), color=t.text_color)
        self.curve = curve
        numbers = self.ticks(axes, [-1, 1, 2, 3, 4], [-1, 1])
        self.play(Create(axes), FadeIn(numbers), Create(curve), FadeIn(name))
        self.play(FadeIn(point))
        self.say(f"Here is sin x, and the point x = {fmt(X0)}. How steep is the curve there?")

        h = ValueTracker(FIRST_H)

        def line() -> VMobject:
            m = forward(X0, h.get_value())
            y0 = math.sin(X0)
            return axes.plot(lambda x: y0 + m * (x - X0), x_range=(X0 - 1.4, X0 + 2.0), color=focus)

        def other() -> Dot:
            x = X0 + h.get_value()
            return Dot(axes.c2p(x, math.sin(x)), color=focus)

        def readout() -> VGroup:
            v = h.get_value()
            lines = VGroup(
                self.code(f"h = {fmt(round(v, 3))}", 26, focus),
                self.code(f"slope = {fmt(round(forward(X0, v), 3))}", 26, focus),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            return lines.move_to(RIGHT * 4.6 + UP * 2.0, aligned_edge=LEFT).shift(LEFT * 1.0)

        sec, dot, text = always_redraw(line), always_redraw(other), always_redraw(readout)
        formula = self.words("(f(x+h) - f(x)) / h", 26, focus).move_to(RIGHT * 4.6 + UP * 0.6)
        self.play(Create(sec), FadeIn(dot), FadeIn(text), FadeIn(formula))
        self.say(
            f"Take a second point h = {fmt(FIRST_H)} further on. "
            "The line through both is a secant. "
            f"Its slope is {fmt(n['first_slope'])}."
        )
        self.say("That slope averages over the whole gap. It doesn't describe the point itself.")
        self.play(h.animate.set_value(0.01), run_time=5)
        self.say("Shrink h. The second point slides in, and the secant turns.")
        self.mark_poster()
        tangent = VGroup(
            self.code(f"cos({fmt(X0)}) = {fmt(n['exact'])}", 26, grad),
            self.code(f"x.grad  # {fmt(n['autograd'])}", 26, grad),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        tangent.next_to(formula, DOWN, buff=0.5).align_to(formula, LEFT)
        self.play(FadeIn(tangent))
        self.say(
            f"In the limit the secant becomes the tangent. Its slope is the derivative, "
            f"cos {fmt(X0)} = {fmt(n['exact'])}."
        )
        self.say("Autograd gives that number directly: sin(x).backward() puts it in x.grad.")
        self.say(
            "Near the point, f(x + h) ≈ f(x) + f′(x)·h. The tangent is that best straight line."
        )
        self.play(FadeOut(VGroup(sec, dot, text, formula, tangent)))
        self.point = point

    # 4. Central difference.
    def central_difference(self) -> None:
        """Storyboard 4: the symmetric secant, and a table of errors."""
        n, t = self.n, self.theme
        axes = self.axes
        focus, sym = t.highlight_color, t.int_color
        y0 = math.sin(X0)
        m_f, m_c = n["first_slope"], n["first_central"]
        fwd = axes.plot(lambda x: y0 + m_f * (x - X0), x_range=(X0 - 1.4, X0 + 2.0), color=focus)
        cen = axes.plot(lambda x: y0 + m_c * (x - X0), x_range=(X0 - 1.6, X0 + 1.8), color=sym)
        ends = VGroup(
            *(Dot(axes.c2p(X0 + s, math.sin(X0 + s)), color=sym) for s in (-FIRST_H, FIRST_H))
        )
        names = VGroup(
            self.words(f"forward: {fmt(m_f)}", 24, focus),
            self.words(f"central: {fmt(m_c)}", 24, sym),
            self.words(f"true: {fmt(n['exact'])}", 24, t.gradient_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        names.move_to(RIGHT * 4.6 + UP * 1.9).shift(LEFT * 0.8)
        self.play(Create(fwd), FadeIn(names[0]))
        self.say(f"Back to h = {fmt(FIRST_H)}. The forward secant looks only to the right.")
        self.play(Create(cen), FadeIn(ends), FadeIn(names[1:]))
        self.say("A central difference uses one point on each side: (f(x+h) - f(x-h)) / 2h.")
        self.say(
            f"Same h, much closer: {fmt(m_c)} against {fmt(m_f)}. "
            "The errors on the two sides cancel."
        )
        self.play(FadeOut(VGroup(fwd, cen, ends, names)))
        self.clear()

        rows = [("h", "forward error", "central error")] + [
            (fmt(h), fmt(f), fmt(c)) for h, f, c in n["table"]
        ]
        xs = (-3.6, 0.0, 3.6)
        table = VGroup()
        for k, row in enumerate(rows):
            line = VGroup()
            for x, text, color in zip(xs, row, (None, focus, sym), strict=True):
                cell = self.code(text, 26, color if k else None)
                line.add(cell.move_to(np.array([x, 1.6 - 0.7 * k, 0])))
            table.add(line)
        self.play(FadeIn(table[0]))
        for line in table[1:]:
            self.play(FadeIn(line), run_time=0.6)
        self.say("Each time h shrinks 10 times, the forward error shrinks about 10 times.")
        self.say(
            "The central error shrinks about 100 times. Forward is first order; central is second."
        )
        self.play(FadeOut(table))

    # 5. Sampled data.
    def sampled(self) -> None:
        """Storyboard 5: torch.gradient on 13 samples."""
        n, t = self.n, self.theme
        start, end, count = SAMPLES
        axes = Axes(
            x_range=(start, end, 0.5),
            y_range=(-1.0, 1.5, 0.5),
            x_length=6.4,
            y_length=4.6,
            axis_config={"color": t.stroke_color},
        ).move_to(LEFT * 3.3 + DOWN * 0.3)
        xs, dy, dy2 = n["xs"].tolist(), n["dy"].tolist(), n["dy2"].tolist()
        sin_curve = axes.plot(
            np.sin, x_range=(start, end), color=t.forward_color, stroke_opacity=0.5
        )
        cos_curve = axes.plot(np.cos, x_range=(start, end), color=t.gradient_color)
        samples = VGroup(
            *(Dot(axes.c2p(x, math.sin(x)), color=t.forward_color, radius=0.06) for x in xs)
        )
        est = VGroup(
            *(
                Dot(axes.c2p(x, d), color=t.highlight_color, radius=0.07)
                for x, d in zip(xs, dy, strict=True)
            )
        )
        est2 = VGroup(
            *(
                Dot(axes.c2p(x, d), color=t.int_color, radius=0.07)
                for x, d in zip(xs, dy2, strict=True)
            )
        )
        legend = VGroup(
            self.words("samples of sin x", 22, t.forward_color),
            self.words("cos x, the true slope", 22, t.gradient_color),
            self.words("torch.gradient", 22, t.highlight_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        legend.move_to(UP * 2.2).align_to(RIGHT * 0.6, LEFT)
        numbers = self.ticks(axes, [-1, 1, 2], [-1, 1])
        self.play(
            Create(axes), FadeIn(numbers), FadeIn(sin_curve), FadeIn(samples), FadeIn(legend[0])
        )
        self.say(
            f"Often there is no formula, only samples: here {int(count)} values of sin x, "
            f"{fmt(xs[1] - xs[0])} apart."
        )
        code = (
            self.block(
                "(dy,) = torch.gradient(y, spacing=(x,))",
                size=17,
            )
            .next_to(legend, DOWN, buff=0.4)
            .align_to(legend, LEFT)
        )
        self.play(
            FadeIn(cos_curve), FadeIn(legend[1]), FadeIn(est), FadeIn(legend[2]), FadeIn(code)
        )
        self.say(
            "torch.gradient estimates the slope at every sample. It returns a tuple, one per dim."
        )
        e0, e1 = n["edge_errors"]
        errs = VGroup(
            self.code(f"inside: error ≤ {fmt(n['inside_error'])}", 20),
            self.code(f"edges: {fmt(e0)} and {fmt(e1)}", 20, t.error_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        errs.next_to(code, DOWN, buff=0.35).align_to(code, LEFT)
        self.play(FadeIn(errs))
        self.say(
            "Inside it uses central differences. At the two ends there is no point on one side."
        )
        self.say(
            "So the edges fall back to one-sided differences, and miss by about ten times more."
        )
        f0, f1 = n["edge_errors_2"]
        fix = VGroup(
            self.code("edge_order=2", 20, t.int_color),
            self.code(f"edges: {fmt(f0)} and {fmt(f1)}", 20, t.int_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        fix.next_to(errs, DOWN, buff=0.35).align_to(errs, LEFT)
        self.play(FadeIn(est2[0]), FadeIn(est2[-1]), FadeIn(fix))
        self.say(
            "edge_order=2 uses three points at each end, which brings the edges close to the rest."
        )
        self.clear()

    # 6. Error against h.
    def error_plot(self) -> None:
        """Storyboard 6: the V-shaped error, and why autograd wins."""
        n, t = self.n, self.theme
        focus, sym = t.highlight_color, t.int_color
        low_h, low_err = -16, -12  # the plot runs from 1e-16 to 1 in h, 1e-12 to 1 in error
        axes = Axes(
            x_range=(0, -low_h, 4),
            y_range=(0, -low_err, 4),
            x_length=6.6,
            y_length=4.6,
            axis_config={"color": t.stroke_color, "include_tip": False},
        ).move_to(LEFT * 3.0 + DOWN * 0.2)

        def at(log_h: float, log_err: float) -> np.ndarray:
            return axes.c2p(log_h - low_h, log_err - low_err)

        def power(p: int) -> str:
            return "1" if p == 0 else f"1e{p}"

        xticks = VGroup(
            *(
                self.code(power(p), 16).next_to(at(p, low_err), DOWN, buff=0.15)
                for p in range(-16, 1, 4)
            )
        )
        yticks = VGroup(
            *(
                self.code(power(p), 16).next_to(at(low_h, p), LEFT, buff=0.15)
                for p in range(-12, 1, 4)
            )
        )
        xlabel = self.words("h", 24).next_to(xticks, DOWN, buff=0.15)
        ylabel = self.words("error", 24).next_to(at(low_h, 0), UP, buff=0.2)

        def series(errors: torch.Tensor, color: str) -> VMobject:
            pts = [
                at(-p, math.log10(e))
                for p, e in zip(POWERS.tolist(), errors.tolist(), strict=True)
                if e > 0
            ]
            return VMobject(stroke_color=color, stroke_width=4).set_points_as_corners(pts)

        def panel(*lines: Text) -> VGroup:
            return VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=0.2)

        fwd, cen = series(n["fwd_err"], focus), series(n["cen_err"], sym)
        legend = panel(
            self.words(f"forward, slope {fmt(round(n['fwd_slope'], 2))}", 22, focus),
            self.words(f"central, slope {fmt(round(n['cen_slope'], 2))}", 22, sym),
        )
        legend.move_to(UP * 2.3).align_to(RIGHT * 1.0, LEFT)
        self.play(Create(axes), FadeIn(xticks), FadeIn(yticks), FadeIn(xlabel), FadeIn(ylabel))
        self.say(f"Now the error at x = {fmt(X0)} for every h from 1 down to 1e-16, in float64.")
        self.say("Both axes are on a log scale, so each step is a factor of 10.")
        self.play(Create(fwd), FadeIn(legend[0]), run_time=2.5)
        self.say(
            f"Start on the right. As h shrinks, the forward error falls along a line of slope "
            f"{fmt(round(n['fwd_slope'], 2))}: first order."
        )
        self.play(Create(cen), FadeIn(legend[1]), run_time=2.5)
        self.say(
            f"The central error falls with slope {fmt(round(n['cen_slope'], 2))}: second order."
        )
        hf, ef = n["best_forward"]
        hc, ec = n["best_central"]
        best = panel(
            self.words(f"forward at best: {fmt(ef)}, at h = {fmt(hf)}", 18, focus),
            self.words(f"central at best: {fmt(ec)}, at h = {fmt(hc)}", 18, sym),
            self.words(f"forward at h = 1e-16: slope {fmt(n['tiny_h'])}", 18, t.error_color),
        )
        best.next_to(legend, DOWN, buff=0.45).align_to(legend, LEFT)
        self.play(FadeIn(best[:2]))
        self.say("Then both turn around. Below their best h, smaller h makes the error worse.")
        self.say("f(x + h) and f(x) agree in almost every digit.")
        self.say(
            "Subtracting them leaves mostly rounding error, and dividing by a tiny h blows it up."
        )
        self.play(FadeIn(best[2]))
        self.say(
            f"At h = 1e-16, x + h rounds back to x, and the forward slope is {fmt(n['tiny_h'])}."
        )
        self.say("So smaller h is not always better.")
        auto = panel(
            self.words(f"autograd error: {fmt(n['autograd_error'])}", 20, t.gradient_color),
            self.words(f"float32 central, at best: {fmt(n['float32_central'])}", 20),
            self.code(f"gradcheck(torch.sin, (x,))  # {n['gradcheck']}", 18),
        )
        auto.next_to(best, DOWN, buff=0.45).align_to(best, LEFT)
        self.play(FadeIn(auto[0]))
        self.say("Autograd has no h. It applies the rule for sin exactly: its error here is 0.")
        self.play(FadeIn(auto[1:]))
        self.say(
            f"In float32 a central difference can't get below about {fmt(n['float32_central'])}."
        )
        self.say("That is why gradcheck tests autograd against central differences in float64.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("f′(x) is the limit of the secant slope as h → 0", 26),
            self.words("central differences: error ~ h²; forward: ~ h", 26),
            self.words("torch.gradient estimates slopes of samples; edges are weakest", 26),
            self.words("autograd computes the derivative, with no h at all", 26),
            self.words(
                "smaller h is not always better: round-off grows", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Every gradient in training comes from autograd, not from differences like these.")
        self.wait(1)
