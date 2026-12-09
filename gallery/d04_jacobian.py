"""D.04 The Jacobian matrix.

Goal: for a map f from n numbers to m numbers, the Jacobian J is the m x n
matrix of partial derivatives ∂fᵢ/∂xⱼ. It is the best linear map near a
point: f(x + δ) ≈ f(x) + J δ. Zoom in on a curved grid and each small cell
becomes the parallelogram J makes from a square, and det J is its area
factor. jacrev builds J one row at a time, jacfwd one column at a time.

Misunderstanding it corrects: that J is laid out inputs by outputs. PyTorch
puts the output dimensions first: a map from 3 numbers to 2 has a 2 x 3
Jacobian, one row per output.

Steps: the (r, θ) grid; the polar map warps it into circles and rays; one
cell, shrinking, beside J applied to the same square, the gap between them
falling with the cell; J entry by entry, its columns the images of a step in
r and a step in θ; det J = r = 2, the area factor, and the cell's area ratio
tending to it; at r = 0 det J = 0 and the cell collapses; jacrev's rows and
jacfwd's columns, equal; a 3 → 2 map and the shape of its Jacobian.

Design choices: instead of moving the camera, the zoom is a separate inset.
Each frame draws the image of a cell of side h, magnified by 1/h, so a
shrinking cell keeps the same size on screen. The parallelogram J·square is
drawn at the same magnification, so where the two meet, the curved cell
really is linear.

Sources: PyTorch docs for ``torch.func.jacrev``, ``torch.func.jacfwd``,
``torch.func.jvp``, ``torch.func.vjp`` and ``torch.linalg.det``.
Encyclopedia entry D.04.

Render it with:

    manim -qm gallery/d04_jacobian.py JacobianFilm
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
    DashedVMobject,
    FadeIn,
    FadeOut,
    Polygon,
    Text,
    Transform,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    always_redraw,
)
from torch.func import jacfwd, jacrev, vmap

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

POINT = (2.0, math.pi / 4)  # r, θ
R_LINES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
T_LINES = tuple(k * math.pi / 8 for k in range(5))
CELL = (0.5, math.pi / 8)  # the highlighted cell: Δr, Δθ
ZOOM_H = (1.0, 0.03)  # the inset cell side, from start to end
INSET = 1.2  # on-screen size of one unit of δ / h in the inset


def polar(p: torch.Tensor) -> torch.Tensor:
    """(r, θ) → (x, y)."""
    return torch.stack([p[..., 0] * torch.cos(p[..., 1]), p[..., 0] * torch.sin(p[..., 1])], -1)


def square(h: float, per_side: int = 21) -> torch.Tensor:
    """The boundary of the square [0, h]², walked once."""
    s = torch.linspace(0, 1, per_side)
    sides = [
        torch.stack([s, 0 * s], 1),
        torch.stack([1 + 0 * s, s], 1),
        torch.stack([1 - s, 1 + 0 * s], 1),
        torch.stack([0 * s, 1 - s], 1),
    ]
    return torch.cat(sides) * h


def cell(h: float) -> dict[str, Any]:
    """The image of a cell of side h at POINT, against J applied to the same square."""
    p = torch.tensor(POINT)
    j = jacrev(polar)(p)
    sq = square(h)
    image = vmap(polar)(p + sq) - polar(p)
    linear = sq @ j.T
    x, y = image[:, 0], image[:, 1]
    area = 0.5 * abs((x * torch.roll(y, -1) - torch.roll(x, -1) * y).sum()).item()
    return {
        "image": image / h,
        "linear": linear / h,
        "gap": ((image - linear).norm(dim=1).max() / h).item(),
        "area_ratio": area / h**2,
    }


def d04_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    p = torch.tensor(POINT)
    j = jacrev(polar)(p)
    origin = torch.tensor([0.0, POINT[1]])
    j0 = jacrev(polar)(origin)

    def three_to_two(x: torch.Tensor) -> torch.Tensor:
        return torch.stack([x[0] * x[1], x[1] + x[2]])

    wide = jacrev(three_to_two)(torch.tensor([1.0, 2.0, 3.0]))
    return {
        "j": j,
        "jacfwd": jacfwd(polar)(p),
        "same": bool(torch.allclose(j, jacfwd(polar)(p))),
        "det": torch.linalg.det(j).item(),
        "image": polar(p),
        "start": cell(ZOOM_H[0]),
        "end": cell(ZOOM_H[1]),
        "j0": j0,
        "det0": torch.linalg.det(j0).item() + 0.0,
        "wide": wide,
        "wide_shape": tuple(wide.shape),
    }


def mat(t: torch.Tensor) -> str:
    """A matrix as nested lists, each number by fmt."""
    return "[" + ", ".join("[" + ", ".join(fmt(v) for v in row) + "]" for row in t.tolist()) + "]"


class JacobianFilm(Film):
    """The D.04 film: a curved map, seen up close, is a matrix."""

    film_id = "d04_jacobian"
    title = "D.04  The Jacobian matrix"

    def construct(self) -> None:
        """Play the film."""
        self.n = d04_numbers()
        self.theme = get_theme()
        self.promise()
        self.warp()
        self.zoom()
        self.entries()
        self.area()
        self.rows_and_columns()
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
            self.words("Up close, a curved map is a matrix.", 30),
            self.words(
                "That matrix is the Jacobian: f(x + δ) ≈ f(x) + J δ.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We bend a grid with polar coordinates, then zoom in until the bend disappears.")
        self.play(FadeOut(lines))

    # 1 and 2. The warp.
    def lines_in(self, axes: Axes, warp: bool) -> VGroup:
        """The (r, θ) grid lines, drawn flat or through the polar map."""
        t = self.theme
        group = VGroup()
        s = torch.linspace(0, 1, 40)
        for r in R_LINES:
            pts = torch.stack([r + 0 * s, T_LINES[-1] * s], 1)
            group.add(self.curve(axes, pts, warp, t.j_hat_color))
        for th in T_LINES:
            pts = torch.stack([R_LINES[0] + (R_LINES[-1] - R_LINES[0]) * s, th + 0 * s], 1)
            group.add(self.curve(axes, pts, warp, t.i_hat_color))
        return group

    def curve(
        self, axes: Axes, pts: torch.Tensor, warp: bool, color: str, width: float = 2
    ) -> VMobject:
        """A polyline of (r, θ) points, mapped by polar() when warp is True."""
        q = polar(pts) if warp else pts
        return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(
            [axes.c2p(a, b) for a, b in q.tolist()]
        )

    def warp(self) -> None:
        """Storyboard 1 and 2: the (r, θ) grid and its image."""
        t = self.theme
        focus = t.highlight_color
        flat = Axes(
            x_range=(0, 3.5, 0.5),
            y_range=(0, 1.75, 0.25),
            x_length=4.6,
            y_length=3.0,
            axis_config={"color": t.stroke_color, "include_tip": False},
        ).move_to(LEFT * 3.9 + DOWN * 0.2)
        plane = Axes(
            x_range=(-0.5, 3.5, 0.5),
            y_range=(-0.5, 3.5, 0.5),
            x_length=4.0,
            y_length=4.0,
            axis_config={"color": t.stroke_color, "include_tip": False},
        ).move_to(RIGHT * 3.0 + DOWN * 0.4)
        self.plane = plane
        names = VGroup(
            self.words("inputs (r, θ)", 22).next_to(flat, UP, buff=0.3),
            self.words("outputs (x, y) = (r cos θ, r sin θ)", 22).next_to(plane, UP, buff=0.2),
            self.code("r →", 18, t.i_hat_color).next_to(flat.x_axis, DOWN, buff=0.15),
            self.code("θ ↑", 18, t.j_hat_color).next_to(flat.y_axis, LEFT, buff=0.15),
        )
        grid = self.lines_in(flat, warp=False)
        self.play(
            Create(flat),
            Create(grid, lag_ratio=0.05),
            FadeIn(names[0]),
            FadeIn(names[2:]),
            run_time=2,
        )
        self.say("On the left, a plain grid of (r, θ): radius along, angle up.")

        r0, th0 = POINT
        dr, dth = CELL
        corners = torch.tensor([[r0, th0], [r0 + dr, th0], [r0 + dr, th0 + dth], [r0, th0 + dth]])
        box = Polygon(
            *(flat.c2p(a, b) for a, b in corners.tolist()), color=focus, fill_opacity=0.25
        )
        s = torch.linspace(0, 1, 20)
        edge = torch.cat(
            [
                torch.stack([r0 + dr * s, th0 + 0 * s], 1),
                torch.stack([r0 + dr + 0 * s, th0 + dth * s], 1),
                torch.stack([r0 + dr * (1 - s), th0 + dth + 0 * s], 1),
                torch.stack([r0 + 0 * s, th0 + dth * (1 - s)], 1),
            ]
        )
        bent = Polygon(
            *(plane.c2p(a, b) for a, b in polar(edge).tolist()), color=focus, fill_opacity=0.25
        )
        self.play(FadeIn(box))
        self.say(f"Mark one cell, at r = {fmt(r0)} and θ = π/4.")
        warped = grid.copy()
        self.play(Create(plane), FadeIn(names[1]))
        self.play(
            Transform(warped, self.lines_in(plane, warp=True)),
            Transform(box.copy(), bent),
            run_time=3,
        )
        self.say("Send every point through x = r cos θ, y = r sin θ.")
        self.say("Lines of r become arcs, and lines of θ become rays.")
        self.say("The map is curved. The marked cell comes out bent, not a rectangle.")
        self.mark_poster()
        self.clear()

    # 3 and 4. The zoom.
    def zoom(self) -> None:
        """Storyboard 3 and 4: a shrinking cell beside J·square."""
        n, t = self.n, self.theme
        focus = t.highlight_color
        h = ValueTracker(ZOOM_H[0])
        origin = LEFT * 3.0 + DOWN * 1.4

        def place(v: torch.Tensor) -> list[np.ndarray]:
            return [origin + INSET * np.array([a, b, 0.0]) for a, b in v.tolist()]

        def bent() -> Polygon:
            c = cell(h.get_value())
            return Polygon(
                *place(c["image"]), color=t.forward_color, fill_opacity=0.35, stroke_width=3
            )

        straight = DashedVMobject(
            Polygon(*place(n["start"]["linear"]), color=focus, stroke_width=4), num_dashes=40
        )

        def readout() -> VGroup:
            c = cell(h.get_value())
            lines = VGroup(
                self.code(f"cell side h = {fmt(round(h.get_value(), 3))}", 22),
                self.code(f"gap / h = {fmt(round(c['gap'], 3))}", 22, t.error_color),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            return lines.move_to(UP * 1.6).align_to(RIGHT * 1.6, LEFT)

        shape, text = always_redraw(bent), always_redraw(readout)
        legend = VGroup(
            self.words("the cell's image, magnified 1/h", 22, t.forward_color),
            self.words("J applied to the same square", 22, focus),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        legend.move_to(DOWN * 0.6).align_to(RIGHT * 1.6, LEFT)
        self.play(FadeIn(shape), FadeIn(text), FadeIn(legend[0]))
        self.say(
            "Now zoom in. This is the image of a cell of side h, "
            "enlarged by 1/h so it stays the same size."
        )
        self.play(Create(straight), FadeIn(legend[1]))
        self.say("The dashed shape is J times the square: a parallelogram, the linear guess.")
        self.play(h.animate.set_value(ZOOM_H[1]), run_time=6)
        end = n["end"]
        self.say(
            f"As the cell shrinks, its image straightens out. The gap falls with h, to "
            f"{fmt(round(end['gap'], 3))} of a side."
        )
        self.say(
            "Close enough, the bent cell is the parallelogram. "
            "That is what f(x + δ) ≈ f(x) + J δ means."
        )
        self.inset = (shape, straight, origin)
        self.play(FadeOut(text), FadeOut(legend))

    # 5. The entries.
    def entries(self) -> None:
        """Storyboard 5: J entry by entry; its columns are the sides of the parallelogram."""
        n, t = self.n, self.theme
        j = n["j"].tolist()
        _, _, origin = self.inset
        col_r = Arrow(
            origin, origin + INSET * np.array([j[0][0], j[1][0], 0]), buff=0, color=t.i_hat_color
        )
        col_t = Arrow(
            origin, origin + INSET * np.array([j[0][1], j[1][1], 0]), buff=0, color=t.j_hat_color
        )
        entries = [
            ("∂x/∂r = cos θ", j[0][0], t.i_hat_color),
            ("∂x/∂θ = -r sin θ", j[0][1], t.j_hat_color),
            ("∂y/∂r = sin θ", j[1][0], t.i_hat_color),
            ("∂y/∂θ = r cos θ", j[1][1], t.j_hat_color),
        ]
        table = VGroup(*(self.code(f"{a} = {fmt(v)}", 22, c) for a, v, c in entries))
        table.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to(UP * 1.5).align_to(
            RIGHT * 0.1, LEFT
        )
        names = self.words("row = one output, column = one input", 20)
        names.next_to(table, DOWN, buff=0.35).align_to(table, LEFT)
        matrix = self.code(f"J = {mat(n['j'])}", 22, t.highlight_color).next_to(
            names, DOWN, buff=0.4
        )
        matrix.align_to(table, LEFT)
        self.play(FadeIn(table[:2]))
        self.say("Build J one entry at a time. Row 1 holds how x changes with r and with θ.")
        self.play(FadeIn(table[2:]), FadeIn(names))
        self.say("Row 2 holds the same for y. Each row is one output; each column is one input.")
        self.play(FadeIn(matrix), Create(col_r), Create(col_t))
        self.say(f"The first column, ({fmt(j[0][0])}, {fmt(j[1][0])}), is where a step in r goes.")
        self.say(f"The second, ({fmt(j[0][1])}, {fmt(j[1][1])}), is where a step in θ goes.")
        self.say("They are the two sides of the parallelogram.")
        self.clear()

    # 6. Area.
    def area(self) -> None:
        """Storyboard 6: det J = r, and r = 0."""
        n, t = self.n, self.theme
        start, end = n["start"], n["end"]
        rows = self.block(
            f"torch.linalg.det(J)  # {fmt(n['det'])}, which is r",
            f"cell area / h², h = {fmt(ZOOM_H[0])}:  {fmt(start['area_ratio'])}",
            f"cell area / h², h = {fmt(ZOOM_H[1])}:  {fmt(end['area_ratio'])}",
            f"J at r = 0: {mat(n['j0'])}",
            f"det J at r = 0  # {fmt(n['det0'])}",
            size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say(
            f"det J is the area factor, from L.08. Here it is {fmt(n['det'])}, the radius r: "
            "cells far from the centre get stretched more."
        )
        self.play(FadeIn(rows[1:3]))
        self.say(
            f"Measure the bent cell itself. Its area ratio tends to {fmt(n['det'])} as it shrinks."
        )
        self.play(FadeIn(rows[3:]))
        rows[3:].set_color(t.error_color)
        self.say(
            "At r = 0 the second column is 0: turning the angle doesn't move the point at all."
        )
        self.say("det J = 0 there, and every cell at the centre is squashed to nothing.")
        self.play(FadeOut(rows))

    # 7. Rows and columns.
    def rows_and_columns(self) -> None:
        """Storyboard 7: jacrev by rows, jacfwd by columns; the shape."""
        n, t = self.n, self.theme
        rows = self.block(
            f"jacrev(f)(p)  # {mat(n['j'])}",
            f"jacfwd(f)(p)  # {mat(n['jacfwd'])}",
            f"torch.allclose(jacrev(f)(p), jacfwd(f)(p))  # {n['same']}",
            "g = lambda x: torch.stack([x[0] * x[1], x[1] + x[2]])   # 3 → 2",
            f"jacrev(g)(x).shape  # torch.Size({list(n['wide_shape'])})",
            size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("jacrev builds J one row at a time: one backward pass per output.")
        self.say("jacfwd builds it one column at a time: one forward pass per input. Same J.")
        self.say(
            "Reverse is cheaper when there are fewer outputs; forward, when there are fewer inputs."
        )
        self.play(FadeIn(rows[3:]))
        rows[4].set_color(t.highlight_color)
        self.say(
            f"Shapes: g takes {n['wide_shape'][1]} numbers and returns {n['wide_shape'][0]}, "
            f"so its Jacobian is {n['wide_shape'][0]} by {n['wide_shape'][1]}."
        )
        self.say("Outputs come first. Each row is the gradient of one output.")
        self.play(FadeOut(rows))

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("J holds ∂fᵢ/∂xⱼ: one row per output, one column per input", 26),
            self.words("near a point, f(x + δ) ≈ f(x) + J δ", 26),
            self.words("columns: where a step in each input goes", 26),
            self.words("|det J| is the local area factor; 0 means squashed", 26),
            self.words(
                "jacrev: rows; jacfwd: columns; shape is (outputs, inputs)",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Backprop chains Jacobians together. That is the multivariate chain rule, D.07.")
        self.wait(1)
