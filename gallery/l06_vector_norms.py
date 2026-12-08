"""L.06 Vector norms.

Goal: a norm is a way to measure the length of a vector, and p chooses which
way. ‖x‖₁ adds the sizes of the parts, ‖x‖₂ is the straight-line length, and
‖x‖∞ keeps only the largest part. The unit ball, every x with ‖x‖ₚ = 1,
shows the choice as a shape: a diamond at p = 1, a circle at p = 2, a square
at p = ∞. Below p = 1 the shape is no longer convex and the formula is not a
norm.

Misunderstanding it corrects: that a vector has one length. The length
depends on p, and two norms can even disagree about which of two vectors is
longer. A second one: that ord=0 and p < 1 are norms; they are computed, but
they break the triangle inequality.

Steps: x = (3, -4) with its 1-, 2-, ∞- and 0-readings; two vectors that the
norms rank differently; the unit ball at p = 2 and F.normalize; p sliding to
1 and to ∞, and the balls nested inside each other; p = 0.5, a star that is
not convex, and the triangle inequality failing; the smallest L1 and L2 balls
that touch a line, and why L1 gives a zero weight; the gradients of the three
norms, and the zero vector; norms along a dim.

Design choices: the ball is drawn from 720 directions, each scaled by
PyTorch's own vector_norm for the current p, so the shape on screen is the
one PyTorch computes. p moves through 1/p, which reaches ∞ at 0. Past
p = 200 the film uses ∞ itself: |xᵢ|ᵖ underflows in float32 there, and the
shape is already a square on screen.

Sources: PyTorch docs for ``torch.linalg.vector_norm`` (``ord``, ``dim``, and
the subgradient at 0), ``Tensor.norm`` and ``nn.functional.normalize`` (its
``eps``). Encyclopedia entry L.06.

Render it with:

    manim -qm gallery/l06_vector_norms.py VectorNormsFilm
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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

X = (3.0, -4.0)
OTHER = (5.0, 0.0)
INF = float("inf")
ORDS = (1.0, 2.0, INF, 0.0)
STAR = 0.5
U, V = (1.0, 0.0), (0.0, 1.0)
LINE_POINT, LINE_STEP = (2.0, 0.0), (-2.0, 1.0)  # the line w1 + 2 w2 = 2
ROWS = ((3.0, -4.0), (6.0, 8.0))
DIRECTIONS = 720
BIG_P = 200.0


def norm(v: Any, p: float) -> float:
    """‖v‖ₚ as PyTorch computes it."""
    return torch.linalg.vector_norm(torch.as_tensor(v, dtype=torch.float32), ord=p).item()


def ball(p: float) -> torch.Tensor:
    """Points with ‖x‖ₚ = 1: each direction divided by its own p-norm."""
    angles = torch.linspace(0, 2 * math.pi, DIRECTIONS + 1)
    dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
    return dirs / torch.linalg.vector_norm(dirs, ord=p, dim=1, keepdim=True)


def p_name(p: float) -> str:
    """P as the film writes it."""
    return "∞" if math.isinf(p) else fmt(p)


def grad(v: Any, p: float) -> torch.Tensor:
    """The gradient of ‖v‖ₚ, from autograd."""
    t = torch.tensor(v, requires_grad=True)
    torch.linalg.vector_norm(t, ord=p).backward()
    assert t.grad is not None
    return t.grad


def closest_on_line(p: float) -> tuple[torch.Tensor, float]:
    """The point of the line with the smallest p-norm, found by PyTorch on a fine grid."""
    t = torch.linspace(-1.0, 2.0, 30001, dtype=torch.float64)
    points = torch.tensor(LINE_POINT, dtype=torch.float64) + t[:, None] * torch.tensor(
        LINE_STEP, dtype=torch.float64
    )
    sizes = torch.linalg.vector_norm(points, ord=p, dim=1)
    k = int(sizes.argmin())
    return points[k].float(), sizes[k].item()


def l06_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X)
    rows = torch.tensor(ROWS)
    l1_point, l1_size = closest_on_line(1.0)
    l2_point, l2_size = closest_on_line(2.0)
    return {
        "x": x,
        "readings": {p: norm(X, p) for p in ORDS},
        "other": {p: norm(OTHER, p) for p in ORDS[:3]},
        "unit": F.normalize(x, dim=0),
        "unit_size": norm(F.normalize(x, dim=0), 2.0),
        "star_sum": norm(np.add(U, V), STAR),
        "star_parts": norm(U, STAR) + norm(V, STAR),
        "triangle": {p: (norm(np.add(U, V), p), norm(U, p) + norm(V, p)) for p in (1.0, 2.0)},
        "midpoint": norm(np.multiply(np.add(U, V), 0.5), STAR),
        "l1_point": l1_point,
        "l1_size": l1_size,
        "l2_point": l2_point,
        "l2_size": l2_size,
        "grads": {p: grad(X, p) for p in (2.0, 1.0, INF)},
        "zero_grad": grad((0.0, 0.0), 2.0),
        "zero_normalize": F.normalize(torch.zeros(2), dim=0),
        # nan as plain floats: the trace stores them, a tensor of nan it does not
        "zero_by_hand": (torch.zeros(2) / torch.linalg.vector_norm(torch.zeros(2))).tolist(),
        "row_norms": torch.linalg.vector_norm(rows, dim=1),
        "row_units": torch.linalg.vector_norm(F.normalize(rows, dim=1), dim=1),
        "old_norm": x.norm().item(),
    }


def vec(t: Any) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v) for v in torch.as_tensor(t).tolist()) + ")"


class VectorNormsFilm(Film):
    """The L.06 film: one vector, several lengths, and the shapes they make."""

    film_id = "l06_vector_norms"
    title = "L.06  Vector norms"

    def construct(self) -> None:
        """Play the film."""
        self.n = l06_numbers()
        self.theme = get_theme()
        self.promise()
        self.readings()
        self.balls()
        self.star()
        self.sparsity()
        self.gradients()
        self.batches()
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

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A norm measures the length of a vector.", 30),
            self.words(
                "p chooses how, and each choice has its own shape.", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say(
            "One vector, several lengths. Then the shapes, where they break, and why it matters."
        )
        self.play(FadeOut(lines))

    # 1. One vector, several lengths.
    def readings(self) -> None:
        """Storyboard 1: (3, -4) and its norms."""
        n, t = self.n, self.theme
        focus = t.highlight_color
        r = n["readings"]
        plane = NumberPlane(
            x_range=(-1, 5, 1),
            y_range=(-5, 1, 1),
            x_length=4.8,
            y_length=4.8,
            background_line_style={"stroke_opacity": 0.4},
        ).move_to(LEFT * 3.6 + DOWN * 0.3)
        o, tip = plane.c2p(0, 0), plane.c2p(*X)
        corner = plane.c2p(X[0], 0)
        arrow = Arrow(o, tip, buff=0, color=t.float_color)
        label = self.words(f"x = {vec(X)}", 24, t.float_color).next_to(tip, RIGHT, buff=0.15)
        self.play(Create(plane))
        self.play(Create(arrow), FadeIn(label))
        self.say(f"Take x = {vec(X)}. How long is it?")

        rows = VGroup(
            self.code(f"vector_norm(x, ord=1)    # {fmt(r[1.0])}", 22),
            self.code(f"vector_norm(x, ord=2)    # {fmt(r[2.0])}", 22),
            self.code(f"vector_norm(x, ord=inf)  # {fmt(r[INF])}", 22),
            self.code(f"vector_norm(x, ord=0)    # {fmt(r[0.0])}", 22, t.muted_text_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        rows.move_to(RIGHT * 2.9 + UP * 1.2)

        legs = VGroup(
            Line(o, corner, color=focus, stroke_width=7),
            Line(corner, tip, color=focus, stroke_width=7),
        )
        sizes = [abs(v) for v in X]
        leg_labels = VGroup(
            self.words(fmt(sizes[0]), 22, focus).next_to(legs[0], UP, buff=0.1),
            self.words(fmt(sizes[1]), 22, focus).next_to(legs[1], RIGHT, buff=0.1),
        )
        self.play(Create(legs), FadeIn(leg_labels))
        self.play(FadeIn(rows[0]))
        self.say(
            f"p = 1 walks along the grid: |{fmt(X[0])}| + |{fmt(X[1])}| = {fmt(r[1.0])}. "
            "The taxicab length."
        )
        self.play(legs.animate.set_stroke(opacity=0.25), arrow.animate.set_color(focus))
        self.play(FadeIn(rows[1]))
        self.say(
            f"p = 2 goes straight: √({fmt(X[0])}² + {fmt(X[1])}²) = {fmt(r[2.0])}. "
            "The everyday length."
        )
        self.play(arrow.animate.set_color(t.float_color), legs[1].animate.set_stroke(opacity=1))
        self.play(FadeIn(rows[2]))
        self.say(f"p = ∞ keeps only the biggest part: max(|x_i|) = {fmt(r[INF])}.")
        self.mark_poster()
        self.play(FadeIn(rows[3]))
        self.say(
            f"ord=0 counts the parts that aren't zero: {fmt(r[0.0])}. Useful, but not a length."
        )
        formula = self.words("‖x‖ₚ = (Σ |xᵢ|ᵖ)^(1/p)", 28, focus).next_to(rows, DOWN, buff=0.5)
        formula.align_to(rows, LEFT)
        self.play(FadeIn(formula))
        self.say("One formula covers them all. p = ∞ is its limit: the biggest part wins.")
        self.play(FadeOut(VGroup(plane, arrow, label, legs, leg_labels, rows, formula)))

        # Two norms can disagree about which vector is longer.
        o_ = n["other"]
        cells = [["", f"x = {vec(X)}", f"y = {vec(OTHER)}", ""]]
        for p, verdict in ((1.0, "x is longer"), (2.0, "same length"), (INF, "y is longer")):
            a, b = r[p], o_[p]
            mark = "x is longer" if a > b else ("y is longer" if b > a else "same length")
            assert mark == verdict  # the captions below say the same
            cells.append([f"ord={p_name(p)}", fmt(a), fmt(b), mark])
        xs = (-4.6, -1.6, 1.4, 4.2)  # column centres
        table = VGroup()
        for k, row in enumerate(cells):
            color = self.theme.highlight_color if k else self.theme.text_color
            line = VGroup()
            for c, (x, text) in enumerate(zip(xs, row, strict=True)):
                cell = self.code(text, 24, color if c == 3 else None)
                line.add(cell.move_to(np.array([x, 1.6 - 0.6 * k, 0])))
            table.add(line)
        self.play(FadeIn(table[0]))
        self.say(f"Now compare x with y = {vec(OTHER)}. Which is longer?")
        self.play(FadeIn(table[1:]))
        self.say(
            "It depends on p. Under p = 1, x is longer; under p = ∞, y is. Under p = 2 they tie."
        )
        self.say("So a vector has no single length. Say which norm you mean.")
        self.play(FadeOut(table))

    # 2 and 3. The unit balls.
    def make_plane(self) -> NumberPlane:
        """A plane for the unit balls, zoomed in on [-2, 2]."""
        return NumberPlane(
            x_range=(-2, 2, 1),
            y_range=(-2, 2, 1),
            x_length=5.2,
            y_length=5.2,
            background_line_style={"stroke_opacity": 0.4},
        ).move_to(LEFT * 3.3 + DOWN * 0.35)

    def curve(self, plane: NumberPlane, p: float, color: str, width: float = 4) -> VMobject:
        """The unit ball of p drawn on ``plane``."""
        points = [plane.c2p(a, b) for a, b in ball(p).tolist()]
        return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(points)

    def balls(self) -> None:
        """Storyboard 2 and 3: the circle, then p sliding to 1 and to ∞."""
        n, t = self.n, self.theme
        focus = t.highlight_color
        plane = self.make_plane()
        self.plane = plane
        inverse = ValueTracker(0.5)  # 1/p: 1 is p = 1, 0.5 is p = 2, 0 is p = ∞

        def current() -> float:
            # Past p = 200, |x_i|^p underflows in float32 and the curve would get
            # nan points; the ball is a square on screen by then, so use ∞.
            s = inverse.get_value()
            return INF if s < 1 / BIG_P else 1.0 / s

        shape = always_redraw(lambda: self.curve(plane, current(), focus))
        direction = n["x"]

        def pierce() -> Dot:
            p = current()
            point = direction / torch.linalg.vector_norm(direction, ord=p)
            return Dot(plane.c2p(*point.tolist()), color=t.float_color, radius=0.07)

        dot = always_redraw(pierce)
        readout = always_redraw(
            lambda: self.words(f"p = {p_name(round(current(), 2))}", 34, focus).move_to(
                RIGHT * 3.2 + UP * 2.2
            )
        )
        ray = DashedLine(
            plane.c2p(0, 0), plane.c2p(*(direction / 2.6).tolist()), color=t.float_color
        )
        self.play(Create(plane))
        self.play(Create(shape), FadeIn(readout))
        self.say(
            "Draw every vector with ‖x‖₂ = 1. That set is the unit ball. At p = 2 it is a circle."
        )
        unit = self.block(
            "F.normalize(x, dim=0)",
            f"# {vec(n['unit'])}, length {fmt(n['unit_size'])}",
            size=22,
        ).move_to(RIGHT * 3.2 + UP * 0.6)
        self.play(Create(ray), FadeIn(dot), FadeIn(unit))
        self.say(
            f"x's direction meets it at x / ‖x‖₂ = {vec(n['unit'])}. F.normalize does exactly this."
        )
        self.play(FadeOut(unit))
        self.play(inverse.animate.set_value(1.0), run_time=3)
        self.say("Slide p down to 1. The circle becomes a diamond: |x₁| + |x₂| = 1.")
        self.play(inverse.animate.set_value(0.0), run_time=3.5)
        self.say("Slide p up toward ∞. The diamond swells into a square: max(|x₁|, |x₂|) = 1.")

        # The three balls together.
        self.remove(shape, dot)
        colors = {1.0: t.int_color, 2.0: t.float_color, INF: focus}
        rings = VGroup(*(self.curve(plane, p, c) for p, c in colors.items()))
        names = VGroup(
            self.words("p = 1", 24, colors[1.0]),
            self.words("p = 2", 24, colors[2.0]),
            self.words("p = ∞", 24, colors[INF]),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        names.move_to(RIGHT * 2.2 + UP * 1.0)
        r = n["readings"]
        order = (
            self.words(f"‖x‖∞ ≤ ‖x‖₂ ≤ ‖x‖₁:   {fmt(r[INF])} ≤ {fmt(r[2.0])} ≤ {fmt(r[1.0])}", 24)
            .next_to(names, DOWN, buff=0.5)
            .align_to(names, LEFT)
        )
        self.play(FadeOut(readout), FadeIn(rings), FadeIn(names))
        self.say("Together they nest: the diamond inside the circle, the circle inside the square.")
        self.play(FadeIn(order))
        self.say("A smaller ball means a bigger norm, so for every x the 1-norm is largest.")
        self.say("All three are convex: the segment between two points of a ball stays inside it.")
        self.play(FadeOut(VGroup(rings, names, order, ray)))

    # 4. Below p = 1.
    def star(self) -> None:
        """Storyboard 4: p = 0.5 is not convex and not a norm."""
        n, t = self.n, self.theme
        plane = self.plane
        bad = t.error_color
        shape = self.curve(plane, STAR, bad)
        tag = self.words("p = 0.5: not convex, not a norm", 26, bad).move_to(RIGHT * 3.2 + UP * 2.2)
        self.play(Create(shape), FadeIn(tag))
        self.say(f"Now p = {fmt(STAR)}. PyTorch still computes the formula, but the ball caves in.")
        u, v = plane.c2p(*U), plane.c2p(*V)
        chord = Line(u, v, color=t.highlight_color, stroke_width=5)
        mid = Dot(plane.c2p(0.5, 0.5), color=t.highlight_color)
        self.play(
            FadeIn(Dot(u, color=t.highlight_color)),
            FadeIn(Dot(v, color=t.highlight_color)),
            Create(chord),
            FadeIn(mid),
        )
        self.say(
            f"(1, 0) and (0, 1) are on it. Their midpoint is outside: its size is "
            f"{fmt(n['midpoint'])}, not at most 1."
        )
        rows = self.block(
            "u, v = (1, 0), (0, 1)",
            f"‖u + v‖ = {fmt(n['star_sum'])}   ‖u‖ + ‖v‖ = {fmt(n['star_parts'])}",
            size=22,
        ).next_to(tag, DOWN, buff=0.5)
        rows[1].set_color(bad)
        checks = VGroup(
            *(
                self.code(f"p = {fmt(p)}:  {fmt(s)} ≤ {fmt(parts)}", 22)
                for p, (s, parts) in n["triangle"].items()
            )
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        checks.next_to(rows, DOWN, buff=0.45).align_to(rows, LEFT)
        self.play(FadeIn(rows))
        self.say(
            f"The triangle inequality fails: going via u and v is shorter, "
            f"{fmt(n['star_parts'])}, than going straight, {fmt(n['star_sum'])}."
        )
        self.play(FadeIn(checks))
        self.say("For p ≥ 1 it always holds. That is the line between a norm and just a formula.")
        self.play(*(FadeOut(m) for m in self.mobjects_without_titles()))

    def mobjects_without_titles(self) -> list[Any]:
        """Everything on screen except the title and the subtitle."""
        keep = set(self.foreground_mobjects)
        return [m for m in self.mobjects if m not in keep]

    # 5. Why L1 gives zeros.
    def sparsity(self) -> None:
        """Storyboard 5: the smallest L1 and L2 balls touching a line."""
        n, t = self.n, self.theme
        plane = self.make_plane()
        start = np.array(LINE_POINT)  # t = 0 and t = 2 keep the line inside the plane
        end = np.array(LINE_POINT) + np.array(LINE_STEP) * 2.0
        line = Line(plane.c2p(*start), plane.c2p(*end), color=t.text_color, stroke_width=4)
        line_name = self.words("the line: w₁ + 2 w₂ = 2", 24)
        line_name.move_to(UP * 2.3).align_to(RIGHT * 0.3, LEFT)
        self.play(Create(plane), Create(line), FadeIn(line_name))
        self.say("Every point on this line fits the data equally well. Which one should we pick?")
        self.say(
            "Regularization picks the one with the smallest norm. "
            "Grow a ball until it touches the line."
        )
        size = ValueTracker(0.05)
        l2 = always_redraw(
            lambda: VMobject(stroke_color=t.float_color, stroke_width=4).set_points_as_corners(
                [
                    plane.c2p(a * size.get_value(), b * size.get_value())
                    for a, b in ball(2.0).tolist()
                ]
            )
        )
        self.add(l2)
        self.play(size.animate.set_value(n["l2_size"]), run_time=2.5)
        p2 = n["l2_point"]
        hit2 = Dot(plane.c2p(*p2.tolist()), color=t.float_color, radius=0.08)
        result = VGroup(
            self.words(f"L2 touches at {vec(p2)}", 24, t.float_color),
        )
        result.move_to(UP * 1.2).align_to(RIGHT * 0.3, LEFT)
        self.play(FadeIn(hit2), FadeIn(result))
        self.say(f"The circle touches at {vec(p2)}. Both weights are non-zero.")
        self.remove(l2)
        self.add(self.curve_scaled(plane, 2.0, n["l2_size"], t.float_color))
        size1 = ValueTracker(0.05)
        l1 = always_redraw(
            lambda: VMobject(stroke_color=t.int_color, stroke_width=4).set_points_as_corners(
                [
                    plane.c2p(a * size1.get_value(), b * size1.get_value())
                    for a, b in ball(1.0).tolist()
                ]
            )
        )
        self.add(l1)
        self.play(size1.animate.set_value(n["l1_size"]), run_time=2.5)
        p1 = n["l1_point"]
        hit1 = Dot(plane.c2p(*p1.tolist()), color=t.int_color, radius=0.1)
        result.add(self.words(f"L1 touches at {vec(p1)}", 24, t.int_color))
        result.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        result.move_to(UP * 1.2).align_to(RIGHT * 0.3, LEFT)
        self.play(FadeIn(hit1), FadeIn(result[1]))
        self.say(f"The diamond touches with a corner, at {vec(p1)}. One weight is exactly 0.")
        why = self.words("corners sit on the axes", 24, t.highlight_color).next_to(
            result, DOWN, buff=0.5
        )
        why.align_to(result, LEFT)
        self.play(FadeIn(why))
        self.say(
            "Its corners stick out along the axes, so they reach the line first. "
            "That is why L1 gives zeros."
        )
        uses = (
            self.block(
                "L1 penalty (lasso): sparse weights",
                "L2 penalty (weight decay): small weights",
                "clip_grad_norm_: caps ‖g‖₂",
                size=18,
            )
            .next_to(why, DOWN, buff=0.5)
            .align_to(why, LEFT)
        )
        self.play(FadeIn(uses))
        self.say(
            "In training: an L1 penalty makes weights sparse, L2 keeps them small, "
            "and clipping caps ‖g‖₂."
        )
        self.play(*(FadeOut(m) for m in self.mobjects_without_titles()))

    def curve_scaled(self, plane: NumberPlane, p: float, r: float, color: str) -> VMobject:
        """The ball of radius r for p, drawn on ``plane``."""
        points = [plane.c2p(a * r, b * r) for a, b in ball(p).tolist()]
        return VMobject(stroke_color=color, stroke_width=4).set_points_as_corners(points)

    # 6. Gradients.
    def gradients(self) -> None:
        """The gradient of each norm at x, and at zero."""
        n, t = self.n, self.theme
        g = n["grads"]
        plane = NumberPlane(
            x_range=(-1, 5, 1),
            y_range=(-6, 1, 1),
            x_length=4.2,
            y_length=4.9,
            background_line_style={"stroke_opacity": 0.4},
        ).move_to(LEFT * 3.8 + DOWN * 0.3)
        tip = np.array(X)
        arrow = Arrow(plane.c2p(0, 0), plane.c2p(*X), buff=0, color=t.float_color)
        self.play(Create(plane), Create(arrow))
        rows = VGroup(
            *(
                self.code(f"∇‖x‖{name} = {vec(g[p])}", 24, t.gradient_color)
                for p, name in ((2.0, "₂"), (1.0, "₁"), (INF, "∞"))
            )
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        rows.move_to(UP * 1.6).align_to(LEFT * 0.9, LEFT)
        notes = (
            "x / ‖x‖₂: the unit vector along x.",
            "sign(x): every part pulls with the same strength.",
            "only the biggest part gets a gradient.",
        )
        for row, p, note in zip(rows, (2.0, 1.0, INF), notes, strict=True):
            end = tip + g[p].numpy()
            grad_arrow = Arrow(plane.c2p(*tip), plane.c2p(*end), buff=0, color=t.gradient_color)
            self.play(FadeIn(row), Create(grad_arrow))
            self.say(f"autograd gives {vec(g[p])} for this norm: {note}")
            self.play(FadeOut(grad_arrow))
        zero = (
            self.block(
                "x = torch.zeros(2, requires_grad=True)",
                f"vector_norm(x).backward()  # x.grad {vec(n['zero_grad'])}",
                f"x / vector_norm(x)  # {vec(n['zero_by_hand'])}",
                f"F.normalize(x, dim=0)  # {vec(n['zero_normalize'])}",
                size=20,
            )
            .next_to(rows, DOWN, buff=0.6)
            .align_to(rows, LEFT)
        )
        zero[2].set_color(t.error_color)
        self.play(FadeIn(zero[:2]))
        self.say("At zero, x / ‖x‖₂ has no direction. PyTorch returns 0, a valid subgradient.")
        self.play(FadeIn(zero[2:]))
        self.say(
            "Dividing by a zero norm by hand gives nan. F.normalize guards it with a tiny eps."
        )
        self.play(FadeOut(VGroup(plane, arrow, rows, zero)))

    # 7. Along a dim.
    def batches(self) -> None:
        """Norms of many vectors at once."""
        n = self.n
        rows = self.block(
            f"X = torch.tensor({[list(r) for r in ROWS]})",
            f"vector_norm(X, dim=1)            # {vec(n['row_norms'])}",
            f"vector_norm(F.normalize(X, dim=1), dim=1)  # {vec(n['row_units'])}",
            f"x.norm()  # {fmt(n['old_norm'])}, the older Tensor.norm",
            size=22,
        ).move_to(UP * 0.5)
        self.play(FadeIn(rows[:2]))
        self.say("dim picks the axis. Each row of X gets its own length.")
        self.play(FadeIn(rows[2:]))
        self.say(
            "F.normalize with dim=1 makes every row length 1, "
            "as embeddings are before cosine similarity."
        )
        self.play(FadeOut(rows))

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("‖x‖₁ adds the parts, ‖x‖₂ goes straight, ‖x‖∞ keeps the biggest", 26),
            self.words("unit balls: diamond, circle, square", 26),
            self.words("p < 1 and ord=0 are computed, but they are not norms", 26),
            self.words("L1's corners give zeros: sparse weights", 26),
            self.words(
                "a vector has no single length: say which norm", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Losses, weight decay, clipping and normalization all choose a norm.")
        self.wait(1)
