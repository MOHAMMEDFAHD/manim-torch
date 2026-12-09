"""D.03 Gradient and gradient fields.

Goal: the gradient ∇f collects the partial derivatives into one vector with
the same shape as x. Drawn at every point it is a field of arrows. Each arrow
crosses the contour line through its point at a right angle, points the way
f climbs fastest, and has length equal to that fastest slope. In PyTorch,
backward() on a scalar puts ∇f in x.grad, and torch.func.grad returns a
function that computes it.

Misunderstanding it corrects: that -∇f points at the minimum. It points
straight across the contour, which on a stretched bowl is not toward the
bottom: here it misses by 36°. A second one: that x.grad holds the gradient
of the last backward(). It adds each new gradient to what is there.

Steps: the contour map of f = 0.5x² + 2y²; the arrow field, and a right angle
between an arrow and its contour; a probe point with u turning round it and
the slope D_u f peaking along ∇f at |∇f|; -∇f against the way to the
minimum; at the minimum the gradient is 0; backward() and x.grad, the same
shape as x, adding up over two calls, zero_(), and a non-scalar output that
backward() refuses; func.grad and func.grad_and_value; eight steps against
the arrows, which zigzag, a teaser for gradient descent (O.02).

Design choices: arrow lengths are drawn at ARROW_SCALE of the gradient's
size, so the field shows both direction and size without crowding. The
contours are the exact level sets, drawn from PyTorch-computed points.

Sources: PyTorch docs for ``Tensor.backward``, ``Tensor.grad``,
``torch.autograd.grad``, ``torch.func.grad`` and
``torch.func.grad_and_value``. Encyclopedia entry D.03.

Render it with:

    manim -qm gallery/d03_gradient.py GradientFilm
"""

from __future__ import annotations

import math
from itertools import pairwise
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
    RightAngle,
    Text,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    always_redraw,
)
from torch.func import grad, grad_and_value, jvp, vmap

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

POINT = (2.0, 0.75)
LEVELS = (0.25, 0.75, 1.5, 3.125, 4.5)  # 3.125 is f at POINT
ARROW_SCALE = 0.1
LR, STEPS = 0.4, 8


def f(v: torch.Tensor) -> torch.Tensor:
    """A stretched bowl: 0.5x² + 2y²."""
    return 0.5 * v[..., 0] ** 2 + 2 * v[..., 1] ** 2


def vec(t: Any) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v) for v in torch.as_tensor(t).tolist()) + ")"


def d03_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    p = torch.tensor(POINT)
    g = grad(f)(p)
    xs, ys = torch.meshgrid(
        torch.arange(-2.5, 2.51, 0.5), torch.arange(-1.5, 1.51, 0.5), indexing="ij"
    )
    grid = torch.stack([xs.flatten(), ys.flatten()], dim=1)
    field = vmap(grad(f))(grid)
    t = torch.linspace(0, 2 * math.pi, 241)
    # Level set f = c: x = √(2c) cos t, y = √(c/2) sin t.
    contours = {
        c: torch.stack([math.sqrt(2 * c) * torch.cos(t), math.sqrt(c / 2) * torch.sin(t)], 1)
        for c in LEVELS
    }
    on_level = max((f(pts) - c).abs().max().item() for c, pts in contours.items())
    tangent = torch.tensor([-g[1].item(), g[0].item()])
    down, to_min = -g, -p
    angle = math.degrees(math.acos((down @ to_min / (down.norm() * to_min.norm())).item()))

    x = p.clone().requires_grad_()
    f(x).backward()
    assert x.grad is not None
    first = x.grad.clone()
    f(x).backward()
    second = x.grad.clone()
    x.grad.zero_()
    zeroed = x.grad.clone()
    try:
        (x**2).backward()
        refused = ""
    except RuntimeError as e:
        refused = str(e)
    g2, value = grad_and_value(f)(p)

    path = [p]
    for _ in range(STEPS):
        path.append(path[-1] - LR * grad(f)(path[-1]))
    return {
        "value": f(p).item(),
        "grad": g,
        "grad_norm": g.norm().item(),
        "grid": grid,
        "field": field,
        "contours": contours,
        "on_level": on_level,
        "tangent_slope": jvp(f, (p,), (tangent / tangent.norm(),))[1].item(),
        "angle": angle,
        "first": first,
        "second": second,
        "zeroed": zeroed,
        "refused": refused,
        "grad_and_value": (g2, value.item()),
        "at_min": grad(f)(torch.zeros(2)),
        "descent": torch.stack(path),
        "descent_values": f(torch.stack(path)),
    }


class GradientFilm(Film):
    """The D.03 film: the gradient as a field of arrows over a contour map."""

    film_id = "d03_gradient"
    title = "D.03  Gradient and gradient fields"

    def construct(self) -> None:
        """Play the film."""
        self.n = d03_numbers()
        self.theme = get_theme()
        self.promise()
        self.contour_map()
        self.field()
        self.probe()
        self.not_downhill()
        self.code_beat()
        self.teaser()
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
            self.words("The gradient is an arrow at every point.", 30),
            self.words(
                "It crosses the contours at right angles and points uphill fastest.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We draw the field, test it with a probe, then fill x.grad in PyTorch.")
        self.play(FadeOut(lines))

    # 1. The map.
    def contour_map(self) -> None:
        """Storyboard 1: contours of a stretched bowl."""
        n, t = self.n, self.theme
        axes = Axes(
            x_range=(-3, 3, 1),
            y_range=(-1.75, 1.75, 0.5),
            x_length=7.2,
            y_length=4.2,
            axis_config={"color": t.stroke_color, "include_tip": False, "stroke_opacity": 0.5},
        ).move_to(LEFT * 2.6 + DOWN * 0.3)
        self.axes = axes
        rings = VGroup()
        for pts in n["contours"].values():
            ring = VMobject(stroke_color=t.forward_color, stroke_width=2.5).set_points_as_corners(
                [axes.c2p(a, b) for a, b in pts.tolist()]
            )
            rings.add(ring)
        p_level = n["value"]
        names = self.code(f"f = {fmt(p_level)}", 18, t.forward_color).next_to(
            axes.c2p(0, math.sqrt(p_level / 2)), UP, buff=0.06
        )
        formula = self.words("f(x, y) = 0.5x² + 2y²", 26, t.forward_color)
        formula.move_to(UP * 2.4).align_to(RIGHT * 1.9, LEFT)
        self.play(Create(axes), FadeIn(formula))
        self.play(Create(rings, lag_ratio=0.2), FadeIn(names), run_time=2.5)
        self.say("A stretched bowl seen from above. Each ring is a contour, where f has one value.")
        self.say("The rings are packed tighter along y: f climbs four times faster that way.")
        self.rings, self.names, self.formula = rings, names, formula

    # 2. The field.
    def field(self) -> None:
        """Storyboard 2: the arrow field, at right angles to the contours."""
        n, t = self.n, self.theme
        axes = self.axes
        arrows = VGroup()
        for (a, b), (ga, gb) in zip(n["grid"].tolist(), n["field"].tolist(), strict=True):
            if ga == 0 and gb == 0:
                continue
            start = axes.c2p(a, b)
            end = axes.c2p(a + ARROW_SCALE * ga, b + ARROW_SCALE * gb)
            arrows.add(
                Arrow(start, end, buff=0, color=t.gradient_color, stroke_width=3,
                      max_tip_length_to_length_ratio=0.3, tip_length=0.12)
            )  # fmt: skip
        self.play(FadeIn(arrows, lag_ratio=0.02), run_time=2.5)
        self.say("Now compute ∇f at a grid of points and draw each one as an arrow.")
        self.say(
            "Every arrow points outward, uphill, "
            "and the arrows are longer where the bowl is steeper."
        )
        p, g = np.array(POINT), n["grad"].numpy()
        dot = Dot(axes.c2p(*p), color=t.text_color, radius=0.07)
        big = Arrow(
            axes.c2p(*p),
            axes.c2p(*(p + ARROW_SCALE * 3.5 * g)),
            buff=0,
            color=t.gradient_color,
            stroke_width=6,
        )
        tangent = np.array([-g[1], g[0]]) / np.linalg.norm(g)
        along = Line(
            axes.c2p(*(p - 0.7 * tangent)), axes.c2p(*(p + 0.7 * tangent)), color=t.highlight_color
        )
        corner = RightAngle(along, big, length=0.22, quadrant=(1, 1), color=t.highlight_color)
        self.play(arrows.animate.set_opacity(0.3), FadeIn(dot), Create(big))
        self.play(Create(along), Create(corner))
        self.say(f"Take the point {vec(POINT)}, on the contour f = {fmt(n['value'])}.")
        self.say(f"There ∇f = {vec(n['grad'])}, and it meets the contour at a right angle.")
        self.say(
            "Along the contour f doesn't change: PyTorch gives a slope of "
            f"{fmt(round(n['tangent_slope'], 6) + 0.0)} that way."
        )
        self.arrows, self.dot, self.big, self.along, self.corner = arrows, dot, big, along, corner

    # 3 and 4. The probe.
    def probe(self) -> None:
        """Storyboard 3 and 4: u turns round the point; D_u f peaks along ∇f."""
        n, t = self.n, self.theme
        axes = self.axes
        p = torch.tensor(POINT)
        theta = ValueTracker(math.radians(160))

        def u() -> torch.Tensor:
            a = theta.get_value()
            return torch.tensor([math.cos(a), math.sin(a)])

        def pointer() -> Arrow:
            d = u().numpy() * 0.9
            return Arrow(
                axes.c2p(*POINT),
                axes.c2p(*(np.array(POINT) + d)),
                buff=0,
                color=t.highlight_color,
                stroke_width=5,
            )

        def dial() -> VGroup:
            s = jvp(f, (p,), (u(),))[1].item()
            bar_max = 2.2
            scale = bar_max / n["grad_norm"]
            frame = Line(RIGHT * 0, RIGHT * bar_max * 2, color=t.stroke_color)
            mid = Line(UP * 0.15, DOWN * 0.15, color=t.stroke_color).move_to(frame.get_center())
            bar = Line(
                frame.get_center(),
                frame.get_center() + RIGHT * s * scale,
                color=t.gradient_color,
                stroke_width=10,
            )
            text = self.code(f"D_u f = {fmt(round(s, 2) + 0.0)}", 24, t.gradient_color)
            group = VGroup(frame, mid, bar)
            text.next_to(group, UP, buff=0.25)
            return VGroup(group, text).move_to(UP * 1.2).align_to(RIGHT * 1.9, LEFT)

        arrow, gauge = always_redraw(pointer), always_redraw(dial)
        self.play(FadeOut(self.along), FadeOut(self.corner), FadeIn(arrow), FadeIn(gauge))
        self.say(
            "Now a probe. A unit vector u turns round the point, and the bar shows the slope D_u f."
        )
        target = math.atan2(n["grad"][1].item(), n["grad"][0].item())
        self.play(theta.animate.set_value(target + 2 * math.pi), run_time=6)
        self.say(
            "The slope is largest when u lines up with ∇f. "
            f"There it equals |∇f| = {fmt(n['grad_norm'])}."
        )
        self.mark_poster()
        self.say("Pointing the other way gives the most negative slope: the fastest way down.")
        self.play(FadeOut(arrow), FadeOut(gauge))

    # 5. Not toward the minimum.
    def not_downhill(self) -> None:
        """-∇f points across the contour, not at the bottom of the bowl."""
        n, t = self.n, self.theme
        axes = self.axes
        p, g = np.array(POINT), n["grad"].numpy()
        down = Arrow(
            axes.c2p(*p),
            axes.c2p(*(p - ARROW_SCALE * 3.5 * g)),
            buff=0,
            color=t.gradient_color,
            stroke_width=6,
        )
        bottom = Dot(axes.c2p(0, 0), color=t.highlight_color, radius=0.08)
        line = DashedLine(axes.c2p(*p), axes.c2p(0, 0), color=t.highlight_color)
        note = VGroup(
            self.words("-∇f: straight across the contour", 22, t.gradient_color),
            self.words("dashed: straight to the minimum", 22, t.highlight_color),
            self.words(f"angle between them: {fmt(round(n['angle'], 1))}°", 22, t.error_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        note.move_to(UP * 1.4).align_to(RIGHT * 1.9, LEFT)
        self.play(FadeOut(self.big), FadeIn(down), FadeIn(bottom), Create(line), FadeIn(note[:2]))
        self.say(
            "Flip the arrow: -∇f is the fastest way down from here. Does it point at the bottom?"
        )
        self.play(FadeIn(note[2]))
        self.say(f"No. It misses by {fmt(round(n['angle'], 1))}°.")
        self.say(
            "It crosses the contour squarely, and on a stretched bowl that isn't toward the bottom."
        )
        at_min = self.code(f"∇f at (0, 0) = {vec(n['at_min'])}", 22).next_to(note, DOWN, buff=0.4)
        at_min.align_to(note, LEFT)
        self.play(FadeIn(at_min))
        self.say(
            "At the minimum itself the gradient is 0: no direction goes up, and no arrow is drawn."
        )
        self.clear()

    # 6. Code.
    def code_beat(self) -> None:
        """Storyboard 5: backward() fills x.grad, which adds up."""
        n, t = self.n, self.theme
        g2, value = n["grad_and_value"]
        rows = self.block(
            f"x = torch.tensor([{fmt(POINT[0])}., {POINT[1]}], requires_grad=True)",
            f"f(x).backward(); x.grad  # {vec(n['first'])}",
            f"f(x).backward(); x.grad  # {vec(n['second'])}",
            f"x.grad.zero_()  # {vec(n['zeroed'])}",
            "(x ** 2).backward()",
            f"# RuntimeError: {n['refused']}",
            f"torch.func.grad(f)(p)  # {vec(n['grad'])}",
            f"torch.func.grad_and_value(f)(p)  # {vec(g2)}, {fmt(value)}",
            size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(
            "In PyTorch: mark x with requires_grad, call backward on f(x), "
            f"and read x.grad, {vec(n['first'])}."
        )
        self.say("x.grad has the same shape as x: one partial for each entry.")
        self.play(FadeIn(rows[2]))
        rows[2].set_color(t.error_color)
        self.say(
            f"Call backward a second time and x.grad becomes {vec(n['second'])}. "
            "It adds each gradient to what is there."
        )
        self.play(FadeIn(rows[3]))
        self.say("That is why training loops zero the gradients before every backward.")
        self.play(FadeIn(rows[4:6]))
        rows[5].set_color(t.error_color)
        self.say("backward needs one number to differentiate. x squared has two, so it refuses.")
        self.play(FadeIn(rows[6:]))
        self.say(
            "torch.func.grad turns f into a new function that returns ∇f. "
            "grad_and_value returns f too."
        )
        self.play(FadeOut(rows))

    # 7. Teaser.
    def teaser(self) -> None:
        """Storyboard 6: walk against the arrows."""
        n, t = self.n, self.theme
        axes = self.axes
        self.play(FadeIn(axes), FadeIn(self.rings), FadeIn(self.arrows.set_opacity(0.3)))
        pts = [axes.c2p(a, b) for a, b in n["descent"].tolist()]
        dots = VGroup(*(Dot(q, color=t.highlight_color, radius=0.06) for q in pts))
        steps = VGroup(
            *(Line(a, b, color=t.highlight_color, stroke_width=3) for a, b in pairwise(pts))
        )
        values = n["descent_values"].tolist()
        note = VGroup(
            self.code(f"x ← x - {fmt(LR)} · ∇f(x)", 20, t.highlight_color),
            self.code(f"f: {fmt(values[0])} → {fmt(values[-1])} in {STEPS} steps", 20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        note.move_to(UP * 1.6).align_to(RIGHT * 1.6, LEFT)
        self.play(FadeIn(dots[0]), FadeIn(note[0]))
        self.say("Last, take small steps against the arrows, from the same point.")
        for k in range(STEPS):
            self.play(Create(steps[k]), FadeIn(dots[k + 1]), run_time=0.5)
        self.play(FadeIn(note[1]))
        self.say(
            f"f falls from {fmt(values[0])} to {fmt(values[-1])}, "
            "but the path zigzags across the narrow way."
        )
        self.say(
            "That is because -∇f doesn't point at the minimum. Gradient descent, O.02, starts here."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("∇f has the same shape as x: one partial per entry", 26),
            self.words("it crosses each contour at a right angle", 26),
            self.words("it points uphill fastest, with slope |∇f|", 26),
            self.words("backward() adds into x.grad: zero it between steps", 26),
            self.words(
                "-∇f is the steepest way down, not the way to the minimum",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Every optimizer in torch.optim starts from the arrows in x.grad.")
        self.wait(1)
