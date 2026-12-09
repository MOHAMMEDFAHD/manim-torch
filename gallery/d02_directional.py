"""D.02 Partial and directional derivatives.

Goal: a function of two inputs has a slope in every direction. Slice its
surface with a vertical plane through the point: along x the slice's slope is
∂f/∂x, along y it is ∂f/∂y, and along a unit vector u it is the directional
derivative D_u f. When f is differentiable, all of these come from the two
partials: D_u f = ∇f · u. In PyTorch that number is a Jacobian-vector
product, which torch.func.jvp computes in one forward pass.

Misunderstanding it corrects: that the steepest way up is along one of the
axes. The slope is largest along ∇f itself, and there it equals |∇f|, more
than either partial. A second one: that ∇f · u gives the slope for every
function. It needs f to be differentiable; |x| + |y| at 0 has a slope of 1
in every axis direction, yet autograd reports a gradient of 0.

Steps: the surface z = x² + 3xy and the point (1, 2); the slice along x,
slope 8; the slice along y, slope 3; the slice turned to u = (0.6, 0.8),
slope 7.2, and ∇f · u = 8 · 0.6 + 3 · 0.8 = 7.2; the slope for every
direction, a wave whose top is |∇f| = 8.54 in the direction of ∇f; jvp
against autograd.grad; a u of length 2, which doubles the answer;
|x| + |y| at 0, where the formula fails.

Design choices: the surface is drawn in a fixed oblique view with its height
scaled down by SQUASH, so it fits beside the slice panel. Slopes are read in
the flat slice panel on the right, where nothing is scaled or foreshortened;
the 3-D view only shows where the slice is taken.

Sources: PyTorch docs for ``torch.func.jvp``, ``torch.func.vmap``,
``torch.func.grad`` and ``torch.autograd.grad``. Encyclopedia entry D.02.

Render it with:

    manim -qm gallery/d02_directional.py DirectionalFilm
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
    Axes,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Polygon,
    Text,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    always_redraw,
)
from torch.func import grad, jvp, vmap

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

POINT = (1.0, 2.0)
U = (0.6, 0.8)
SQUASH = 0.1  # height scale of the drawn surface
AZIM, ELEV = math.radians(-35), math.radians(38)
BOX = ((-6.6, -0.6), (-2.6, 2.1))  # screen area for the surface: x range, y range
ANGLES = 361  # directions for the slope wave


def f(p: torch.Tensor) -> torch.Tensor:
    """The surface: x² + 3xy."""
    return p[..., 0] ** 2 + 3 * p[..., 0] * p[..., 1]


def kink(p: torch.Tensor) -> torch.Tensor:
    """|x| + |y|, which has a corner at 0."""
    return p.abs().sum(-1)


def slope(direction: Any, point: Any = POINT, fn: Any = f) -> float:
    """D_u f at the point, by forward mode: one jvp."""
    p = torch.as_tensor(point, dtype=torch.float32)
    u = torch.as_tensor(direction, dtype=torch.float32)
    return jvp(fn, (p,), (u,))[1].item()


def unit(theta: float) -> tuple[float, float]:
    """The unit vector at angle theta (radians)."""
    return (math.cos(theta), math.sin(theta))


def d02_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    p = torch.tensor(POINT)
    u = torch.tensor(U)
    g = grad(f)(p)
    pr = p.clone().requires_grad_()
    (g_reverse,) = torch.autograd.grad(f(pr), pr)
    thetas = torch.linspace(0, 2 * math.pi, ANGLES)
    dirs = torch.stack([torch.cos(thetas), torch.sin(thetas)], dim=1)
    wave = vmap(lambda d: jvp(f, (p,), (d,))[1])(dirs)
    top = int(wave.argmax())
    rim = p + dirs[:, None, :] * torch.linspace(-1, 1, 21)[None, :, None]
    heights = f(rim)
    zero = torch.zeros(2)
    e1 = torch.tensor([1.0, 0.0])
    h = 1e-4
    return {
        "value": f(p).item(),
        "slice_low": heights.min().item() - f(p).item(),
        "slice_high": heights.max().item(),
        "grad": g,
        "grad_reverse": g_reverse,
        "dx": slope((1.0, 0.0)),
        "dy": slope((0.0, 1.0)),
        "du": slope(U),
        "dot": torch.dot(g, u).item(),
        "u_length": torch.linalg.vector_norm(u).item(),
        "double": slope((2 * U[0], 2 * U[1])),
        "wave": wave,
        "thetas": thetas,
        "top_slope": wave[top].item(),
        "top_angle": math.degrees(thetas[top].item()),
        "grad_norm": torch.linalg.vector_norm(g).item(),
        "grad_angle": math.degrees(math.atan2(g[1].item(), g[0].item())),
        "kink_grad": grad(kink)(zero),
        "kink_jvp": jvp(kink, (zero,), (e1,))[1].item(),
        "kink_right": ((kink(zero + h * e1) - kink(zero)) / h).item(),
        "kink_left": ((kink(zero - h * e1) - kink(zero)) / h).item(),
    }


class DirectionalFilm(Film):
    """The D.02 film: slicing a surface in every direction."""

    film_id = "d02_directional"
    title = "D.02  Partial and directional derivatives"

    def construct(self) -> None:
        """Play the film."""
        self.n = d02_numbers()
        self.theme = get_theme()
        self.fit_view()
        self.promise()
        self.surface()
        self.slices()
        self.formula()
        self.steepest()
        self.code_beat()
        self.corner()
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

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A surface has a slope in every direction.", 30),
            self.words(
                "Two partial derivatives give all of them: D_u f = ∇f · u.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We slice a surface along x, along y, then along any direction we like.")
        self.play(FadeOut(lines))

    # The oblique view.
    def at(self, x: float, y: float, z: float) -> np.ndarray:
        """A point of the surface on screen: turn, tilt, then place on the left."""
        dx, dy, dz = x - POINT[0], y - POINT[1], (z - self.n["value"]) * SQUASH
        sx = dx * math.cos(AZIM) - dy * math.sin(AZIM)
        depth = dx * math.sin(AZIM) + dy * math.cos(AZIM)
        sy = dz * math.cos(ELEV) + depth * math.sin(ELEV)
        scale, ox, oy = self.fit
        return np.array([sx * scale + ox, sy * scale + oy, 0.0])

    def fit_view(self) -> None:
        """Scale and place the view so the surface fills BOX and nothing else."""
        self.fit = (1.0, 0.0, 0.0)
        # The floor sits 1 below the lowest point of the surface or of any slice.
        corners = min(self.height(POINT[0] + a, POINT[1] + b) for a in (-1, 1) for b in (-1, 1))
        floor = min(corners, self.n["value"] + self.n["slice_low"]) - 1
        self.floor = floor
        pts = [
            self.at(POINT[0] + a, POINT[1] + b, z)
            for a in np.linspace(-1, 1, 9)
            for b in np.linspace(-1, 1, 9)
            for z in (floor, self.height(POINT[0] + a, POINT[1] + b), self.n["slice_high"])
        ]
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        (left, right), (bottom, top) = BOX
        scale = min((right - left) / (max(xs) - min(xs)), (top - bottom) / (max(ys) - min(ys)))
        ox = (left + right) / 2 - scale * (max(xs) + min(xs)) / 2
        oy = (bottom + top) / 2 - scale * (max(ys) + min(ys)) / 2
        self.fit = (scale, ox, oy)

    def height(self, x: float, y: float) -> float:
        """F at (x, y), from PyTorch."""
        return f(torch.tensor([x, y])).item()

    def surface(self) -> None:
        """Storyboard 1: the surface and the point."""
        n, t = self.n, self.theme
        steps = np.linspace(-1.0, 1.0, 9)
        fine = np.linspace(-1.0, 1.0, 40)
        mesh = VGroup()
        for s in steps:
            for along_x in (True, False):
                pts = []
                for r in fine:
                    x, y = (POINT[0] + r, POINT[1] + s) if along_x else (POINT[0] + s, POINT[1] + r)
                    pts.append(self.at(x, y, self.height(x, y)))
                mesh.add(
                    VMobject(
                        stroke_color=t.forward_color, stroke_width=1.5, stroke_opacity=0.55
                    ).set_points_as_corners(pts)
                )
        base = VGroup()
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        base_pts = [self.at(POINT[0] + a, POINT[1] + b, self.floor) for a, b in corners]
        base.add(Polygon(*base_pts, stroke_color=t.stroke_color, stroke_width=1, fill_opacity=0))
        dot = Dot(self.at(*POINT, n["value"]), color=t.text_color, radius=0.08)
        drop = DashedLine(
            self.at(*POINT, self.floor), self.at(*POINT, n["value"]), color=t.muted_text_color
        )
        name = self.words("z = x² + 3xy", 26, t.forward_color).move_to(LEFT * 5.2 + UP * 2.6)
        label = self.words(
            f"({fmt(POINT[0])}, {fmt(POINT[1])}), f = {fmt(n['value'])}", 22
        ).next_to(dot, LEFT, buff=0.2)
        self.play(Create(base), Create(mesh, lag_ratio=0.02), FadeIn(name), run_time=2.5)
        self.play(FadeIn(dot), Create(drop), FadeIn(label))
        self.say(
            f"Here is the surface z = x² + 3xy, and the point ({fmt(POINT[0])}, {fmt(POINT[1])}), "
            f"where f = {fmt(n['value'])}."
        )
        self.mesh, self.base, self.point, self.drop, self.label = mesh, base, dot, drop, label

    # Slices.
    def slices(self) -> None:
        """Storyboard 2 to 4: the slice along x, along y, then along u."""
        n, t = self.n, self.theme
        focus, grad_c = t.highlight_color, t.gradient_color
        theta = ValueTracker(0.0)
        span = (-1.0, 1.0)
        top = n["slice_high"]

        def along(r: float) -> tuple[float, float]:
            c, s = unit(theta.get_value())
            return (POINT[0] + r * c, POINT[1] + r * s)

        def curtain() -> Polygon:
            a, b = along(span[0]), along(span[1])
            pts = [
                self.at(*a, self.floor),
                self.at(*b, self.floor),
                self.at(*b, top),
                self.at(*a, top),
            ]
            return Polygon(*pts, stroke_width=0, fill_color=focus, fill_opacity=0.12)

        def slice_curve() -> VMobject:
            pts = [self.at(*along(r), self.height(*along(r))) for r in np.linspace(*span, 50)]
            return VMobject(stroke_color=focus, stroke_width=3).set_points_as_corners(pts)

        def tangent3d() -> Line:
            d = slope(unit(theta.get_value()))
            a, b = along(-0.6), along(0.6)
            return Line(
                self.at(*a, n["value"] - 0.6 * d),
                self.at(*b, n["value"] + 0.6 * d),
                color=grad_c,
                stroke_width=7,
            )

        def arrow_u() -> Arrow:
            c, s = unit(theta.get_value())
            start = self.at(*POINT, self.floor)
            end = self.at(POINT[0] + 0.8 * c, POINT[1] + 0.8 * s, self.floor)
            return Arrow(start, end, buff=0, color=focus, stroke_width=5)

        # The flat slice panel: g(r) = f(p + r u) against r.
        axes = Axes(
            x_range=(-1, 1, 0.5),
            y_range=(0, 20, 5),
            x_length=4.6,
            y_length=3.3,
            axis_config={"color": t.stroke_color, "include_tip": False},
        ).move_to(RIGHT * 3.8 + DOWN * 1.0)
        ticks = VGroup(
            *(self.code(fmt(v), 16).next_to(axes.c2p(v, 0), DOWN, buff=0.12) for v in (-1, 1)),
            *(self.code(fmt(v), 16).next_to(axes.c2p(-1, v), LEFT, buff=0.12) for v in (10, 20)),
        )
        r_name = self.words("distance along the slice", 18).next_to(axes, DOWN, buff=0.35)

        def flat_curve() -> VMobject:
            c, s = unit(theta.get_value())
            pts = [
                axes.c2p(r, self.height(POINT[0] + r * c, POINT[1] + r * s))
                for r in np.linspace(*span, 60)
            ]
            return VMobject(stroke_color=focus, stroke_width=3).set_points_as_corners(pts)

        def flat_tangent() -> Line:
            d = slope(unit(theta.get_value()))
            return Line(
                axes.c2p(-0.6, n["value"] - 0.6 * d),
                axes.c2p(0.6, n["value"] + 0.6 * d),
                color=grad_c,
                stroke_width=7,
            )

        def readout() -> VGroup:
            th = theta.get_value()
            c, s = unit(th)
            lines = VGroup(
                self.code(f"u = ({fmt(round(c, 2) + 0.0)}, {fmt(round(s, 2) + 0.0)})", 22, focus),
                self.code(f"slope = {fmt(round(slope((c, s)), 2) + 0.0)}", 22, grad_c),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
            return lines.move_to(UP * 2.5).align_to(RIGHT * 1.4, LEFT)

        pieces = [
            always_redraw(m)
            for m in (curtain, slice_curve, tangent3d, arrow_u, flat_curve, flat_tangent, readout)
        ]
        center = Dot(axes.c2p(0, n["value"]), color=t.text_color, radius=0.06)
        self.play(Create(axes), FadeIn(ticks), FadeIn(r_name))
        self.play(*(FadeIn(m) for m in pieces), FadeIn(center))
        self.say("Cut the surface with a vertical plane along x. The cut is an ordinary curve.")
        self.say("On the right is the same curve, laid flat. Its slope at the point is ∂f/∂x.")
        partials = VGroup(self.code(f"∂f/∂x = {fmt(n['dx'])}", 22, grad_c))
        partials.move_to(UP * 2.5).align_to(RIGHT * 4.8, LEFT)
        self.play(FadeIn(partials[0]))
        self.say(f"∂f/∂x = 2x + 3y = {fmt(n['dx'])}. y is held fixed; only x moves.")
        self.play(theta.animate.set_value(math.pi / 2), run_time=3)
        partials.add(self.code(f"∂f/∂y = {fmt(n['dy'])}", 22, grad_c))
        partials.arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to(UP * 2.5).align_to(
            RIGHT * 4.8, LEFT
        )
        self.play(FadeIn(partials[1]))
        self.say(f"Turn the plane to point along y. Now x is fixed: ∂f/∂y = 3x = {fmt(n['dy'])}.")
        angle = math.atan2(U[1], U[0])
        self.play(theta.animate.set_value(angle), run_time=2.5)
        self.say(
            f"Any direction works. For u = ({fmt(U[0])}, {fmt(U[1])}) the slope is "
            f"{fmt(n['du'])}: the directional derivative D_u f."
        )
        self.mark_poster()
        self.theta, self.partials, self.pieces = theta, partials, pieces
        self.slice_axes = VGroup(axes, ticks, r_name, center)

    def formula(self) -> None:
        """Storyboard 5: ∇f · u matches."""
        n, t = self.n, self.theme
        g = n["grad"].tolist()
        line = self.code(
            f"∇f · u = {fmt(g[0])}·{fmt(U[0])} + {fmt(g[1])}·{fmt(U[1])} = {fmt(n['dot'])}",
            22,
            t.highlight_color,
        )
        line.move_to(UP * 1.6).align_to(RIGHT * 1.4, LEFT)
        self.play(FadeIn(line))
        self.say(
            f"Now put the two partials together. ∇f = ({fmt(g[0])}, {fmt(g[1])}), and "
            f"∇f · u = {fmt(n['dot'])}. The same slope."
        )
        self.say("So two numbers, the partials, give the slope in every direction.")
        self.say(
            "That holds whenever f is smooth at the point. "
            "Near it, the surface is nearly a flat plane."
        )
        self.formula_line = line

    def steepest(self) -> None:
        """Every direction at once: the slope wave and its top."""
        n, t = self.n, self.theme
        self.clear()
        axes = Axes(
            x_range=(0, 360, 90),
            y_range=(-10, 10, 5),
            x_length=8.5,
            y_length=4.4,
            axis_config={"color": t.stroke_color, "include_tip": False},
        ).move_to(LEFT * 1.4 + DOWN * 0.4)
        ticks = VGroup(
            *(
                self.code(f"{v}°", 16).next_to(axes.c2p(v, -10), DOWN, buff=0.12)
                for v in range(0, 361, 90)
            ),
            *(self.code(fmt(v), 16).next_to(axes.c2p(0, v), LEFT, buff=0.12) for v in (-10, 0, 10)),
        )
        name = self.words("direction of u", 20).next_to(ticks, DOWN, buff=0.15)
        pts = [
            axes.c2p(math.degrees(a), d)
            for a, d in zip(n["thetas"].tolist(), n["wave"].tolist(), strict=True)
        ]
        wave = VMobject(stroke_color=t.gradient_color, stroke_width=4).set_points_as_corners(pts)
        self.play(Create(axes), FadeIn(ticks), FadeIn(name))
        self.play(Create(wave), run_time=3)
        self.say("Now every direction at once: the slope D_u f as u turns all the way round.")
        self.say("The slope rises and falls like a wave. Opposite directions give opposite slopes.")
        top = Dot(axes.c2p(n["top_angle"], n["top_slope"]), color=t.highlight_color, radius=0.08)
        notes = VGroup(
            self.words(
                f"steepest: {fmt(n['top_slope'])} at {fmt(round(n['top_angle']))}°",
                22,
                t.highlight_color,
            ),
            self.words(f"|∇f| = {fmt(n['grad_norm'])}", 22, t.gradient_color),
            self.words(f"∇f points at {fmt(round(n['grad_angle'], 1))}°", 22, t.gradient_color),
            self.words(f"∂f/∂x = {fmt(n['dx'])}, ∂f/∂y = {fmt(n['dy'])}", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        notes.move_to(UP * 1.2).align_to(RIGHT * 3.6, LEFT)
        self.play(FadeIn(top), FadeIn(notes[0]))
        self.say(f"The top of the wave is {fmt(n['top_slope'])}, not along x or y.")
        self.play(FadeIn(notes[1:]))
        self.say(
            f"It is |∇f| = {fmt(n['grad_norm'])}, in the direction of ∇f itself. "
            "Both partials are smaller."
        )
        self.say("So the steepest way up is along the gradient, not along an axis.")
        self.say("Gradient descent steps the opposite way, along -∇f, where the slope is lowest.")
        self.clear()

    def code_beat(self) -> None:
        """The same numbers in code: forward mode and reverse mode."""
        n, t = self.n, self.theme
        g, gr = n["grad"], n["grad_reverse"]
        rows = self.block(
            "f = lambda p: p[0]**2 + 3 * p[0] * p[1]",
            f"p = torch.tensor([{fmt(POINT[0])}., {fmt(POINT[1])}.])",
            f"u = torch.tensor([{U[0]}, {U[1]}])",
            f"torch.func.jvp(f, (p,), (u,))[1]  # {fmt(n['du'])}",
            f"torch.autograd.grad(f(p), p)[0]  # ({fmt(gr[0])}, {fmt(gr[1])})",
            f"torch.func.jvp(f, (p,), (2 * u,))[1]  # {fmt(n['double'])}",
            size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:4]))
        self.say(
            "In PyTorch, jvp gives D_u f in one forward pass. That is forward mode, from D.09."
        )
        self.play(FadeIn(rows[4]))
        self.say(
            f"autograd.grad gives all the partials at once, ({fmt(g[0])}, {fmt(g[1])}): "
            "reverse mode."
        )
        self.say("Training needs every partial of one loss, so it uses reverse mode.")
        self.play(FadeIn(rows[5]))
        rows[5].set_color(t.error_color)
        self.say(
            f"jvp does not check that u has length 1. Double u and you get {fmt(n['double'])}. "
            "For a slope, use a unit vector."
        )
        self.play(FadeOut(rows))

    def corner(self) -> None:
        """Edge case: |x| + |y| at 0, where ∇f · u fails."""
        n, t = self.n, self.theme
        kg = n["kink_grad"].tolist()
        rows = self.block(
            "f = lambda p: p.abs().sum()   # |x| + |y|",
            f"step right along x: slope {fmt(round(n['kink_right'], 3))}",
            f"step left along x:  slope {fmt(round(n['kink_left'], 3))}",
            f"torch.func.grad(f)(0)  # ({fmt(kg[0])}, {fmt(kg[1])})",
            f"jvp along x  # {fmt(n['kink_jvp'])}",
            size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("One warning. Take |x| + |y|, a pyramid with its point at the origin.")
        self.play(FadeIn(rows[1:3]))
        self.say(
            f"Step right along x and it climbs with slope {fmt(round(n['kink_right'], 3))}. "
            f"Step left, and it climbs with slope {fmt(round(n['kink_left'], 3))} too."
        )
        self.say("A slope that is the same in opposite directions can't come from any ∇f · u.")
        self.play(FadeIn(rows[3:]))
        rows[3:].set_color(t.error_color)
        self.say("PyTorch still returns a gradient of 0 there: a valid choice, but not a slope.")
        self.say("∇f · u needs f to be differentiable at the point. At a corner it isn't.")
        self.play(FadeOut(rows))

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("∂f/∂x: the slope of the slice along x, with y held fixed", 26),
            self.words("D_u f: the slope of the slice along a unit vector u", 26),
            self.words("if f is differentiable: D_u f = ∇f · u, one jvp", 26),
            self.words("the steepest slope is |∇f|, along ∇f", 26),
            self.words(
                "the steepest way up is the gradient, not an axis", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Every step of gradient descent relies on this: -∇f is the steepest way down.")
        self.wait(1)
