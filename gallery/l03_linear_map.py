"""L.03 A matrix as a linear map.

Goal: a matrix moves the whole plane, and its columns say where î and ĵ land.
Every other vector follows, because A @ x is x[0] times the first column plus
x[1] times the second. Grid lines stay straight, parallel and evenly spaced,
and the origin stays put.

Misunderstanding it corrects: that nn.Linear is a linear map. With its bias
it moves the origin, so it is affine. And with no activation between them, two
nn.Linear layers collapse into one matrix, which is why networks need one.

Steps: î, ĵ and the columns of A; apply A and follow x; linearity checked
with numbers; one map after another is the product A @ B, and order matters;
nn.Linear's bias moves the origin; rotation, scaling, and a projection that
sends î and ĵ to the same point, so it has no inverse.

Sources: PyTorch docs for ``torch.matmul``, ``torch.linalg.matrix_rank``,
``torch.linalg.det`` and ``nn.Linear``. Encyclopedia entry L.03.

Render it with:

    manim -qm gallery/l03_linear_map.py LinearMapFilm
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
    UR,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Text,
    VGroup,
)

from _film import Film
from manim_torch import TorchLinearMapScene
from manim_torch.core.format import fmt
from manim_torch.core.linear_map import column_sum, linear_map_2d

A = [[2.0, 1.0], [0.0, 1.0]]
X = [1.0, 1.0]
ROTATION = [[0.0, -1.0], [1.0, 0.0]]
SCALING = [[1.5, 0.0], [0.0, 0.5]]
PROJECTION = [[1.0, 1.0], [0.5, 0.5]]
Z = [-1.0, 2.0]
ALPHA, BETA = 2.0, 3.0
BIAS = [1.0, -0.5]


def point(v: torch.Tensor) -> str:
    """A 2-vector written as (a, b), with fmt for each number."""
    return f"({fmt(v[0])}, {fmt(v[1])})"


def l03_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a, x = torch.tensor(A), torch.tensor(X)
    rotation, scaling, projection = (torch.tensor(m) for m in (ROTATION, SCALING, PROJECTION))
    turn = linear_map_2d(rotation).matrix  # float64, so 90 comes out as exactly 90
    angle = math.degrees(torch.atan2(turn[1, 0], turn[0, 0]).item())
    z = torch.tensor(Z)
    left = a @ (ALPHA * x + BETA * z)
    right = ALPHA * (a @ x) + BETA * (a @ z)
    product = a @ rotation
    layer = torch.nn.Linear(2, 2)
    with torch.no_grad():
        layer.weight.copy_(a)
        layer.bias.copy_(torch.tensor(BIAS))
    origin_image = layer(torch.zeros(2)).detach()
    # B first, then A, with no activation between: one matrix, A @ B.
    first_layer = torch.nn.Linear(2, 2, bias=False)
    second_layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        first_layer.weight.copy_(rotation)
        second_layer.weight.copy_(a)
    stacked = torch.nn.Sequential(first_layer, second_layer)(x).detach()
    p = torch.tensor(PROJECTION)
    return {
        "z": z,
        "linear_left": left,
        "linear_right": right,
        "product": product,
        "product_info": linear_map_2d(product),
        "reverse": rotation @ a,
        "origin_image": origin_image,
        "layer_x": layer(x).detach(),
        "stacked": stacked,
        "p_i": p @ torch.tensor([1.0, 0.0]),
        "p_j": p @ torch.tensor([0.0, 1.0]),
        "a": a,
        "x": x,
        "map": linear_map_2d(a),
        "sum": column_sum(a, x),
        "a_at_x": a @ x,
        "rotation": (rotation, linear_map_2d(rotation), angle),
        "scaling": (scaling, linear_map_2d(scaling)),
        "projection": (projection, linear_map_2d(projection)),
    }


class LinearMapFilm(Film, TorchLinearMapScene):
    """The L.03 film: columns are where the basis vectors land."""

    film_id = "l03_linear_map"
    title = "L.03  A matrix as a linear map"

    def construct(self) -> None:
        """Play the film."""
        n = l03_numbers()
        self.promise()
        self.basis(n)
        self.move(n)
        self.linearity(n)
        self.compose(n)
        self.affine(n)
        self.gallery(n)
        self.code(n)

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.text("A matrix moves the whole plane.", size=32),
            self.text("Its columns say where î and ĵ land.", self.theme.highlight_color, 28),
        ).arrange(DOWN, buff=0.35)
        card = self.backed(lines)
        self.play(FadeIn(card))
        self.add_foreground_mobjects(card)
        self.say("Follow two arrows, and every other vector follows them.")
        self.remove_foreground_mobjects(card)
        self.play(FadeOut(card))

    def corner_note(self, *lines: str) -> VGroup:
        """A few lines of text on a dark box, top left under the title."""
        group = VGroup(*(self.text(line, size=24) for line in lines))
        group.arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        group.to_corner(UP + LEFT, buff=0.6).shift(DOWN * 0.5)
        return self.backed(group)

    def linearity(self, n: dict[str, Any]) -> None:
        """Linearity, checked with numbers."""
        note = self.corner_note(
            f"z = {point(n['z'])}",
            f"A({fmt(ALPHA)}x + {fmt(BETA)}z) = {point(n['linear_left'])}",
            f"{fmt(ALPHA)}·Ax + {fmt(BETA)}·Az = {point(n['linear_right'])}",
        )
        self.play(FadeIn(note))
        self.add_foreground_mobjects(note)
        self.say("That is what 'linear' means: mix vectors first or map them first, same answer.")
        self.say(f"For x and z = {point(n['z'])}: both sides give {point(n['linear_left'])}.")
        self.remove_foreground_mobjects(note)
        self.play(FadeOut(note))

    def compose(self, n: dict[str, Any]) -> None:
        """One map after another is the product of the matrices."""
        rotation = n["rotation"][0]
        self.show_matrix(rotation)
        self.apply_torch_matrix(rotation, path_arc=math.pi / 2)
        self.say("First turn the plane a quarter turn: call that B.")
        self.show_matrix(n["a"])
        self.apply_torch_matrix(n["a"])
        first, second = n["product_info"].columns
        self.say(f"Then apply A. Now î sits at {point(first)} and ĵ at {point(second)}.")
        self.show_matrix(n["product"], name="A @ B =")
        self.say("Those are the columns of the single matrix A @ B. Two moves, one matrix.")
        note = self.corner_note(
            f"B @ A has columns {point(n['reverse'][:, 0])}, {point(n['reverse'][:, 1])}"
        )
        self.play(FadeIn(note))
        self.add_foreground_mobjects(note)
        self.say("B @ A is a different matrix: the order of the moves matters.")
        self.say(
            "Two nn.Linear layers with nothing between them collapse into one matrix like this."
        )
        self.say("That is why networks put an activation, such as ReLU, between layers.")
        self.remove_foreground_mobjects(note)
        self.play(FadeOut(note))
        self.undo_last()
        self.undo_last(path_arc=-math.pi / 2)

    def affine(self, n: dict[str, Any]) -> None:
        """nn.Linear's bias moves the origin."""
        self.show_matrix(n["a"])
        origin = Dot([0, 0, 0], color=self.theme.error_color)
        self.play(FadeIn(origin))
        note = self.corner_note(
            f"layer = nn.Linear(2, 2), weight A, bias {point(torch.tensor(BIAS))}",
            f"layer(torch.zeros(2)) = {point(n['origin_image'])}",
        )
        self.play(FadeIn(note))
        self.add_foreground_mobjects(note)
        target = [*n["origin_image"].tolist(), 0.0]
        self.play(origin.animate.move_to(target), run_time=1.5)
        self.say(
            f"nn.Linear adds a bias after A. Zero no longer stays at zero: it goes to "
            f"{point(n['origin_image'])}."
        )
        self.say("A map that moves the origin is not linear. With a bias, nn.Linear is affine.")
        self.remove_foreground_mobjects(note)
        self.play(FadeOut(note), FadeOut(origin))

    def text(self, words: str, color: str | None = None, size: float = 26) -> Text:
        """A label in the theme's font."""
        return Text(
            words, font=self.theme.font, font_size=size, color=color or self.theme.text_color
        )

    def basis(self, n: dict[str, Any]) -> None:
        """Beats 1 to 3: the basis vectors, the matrix, and x."""
        i_label = self.backed(self.text("î", self.theme.i_hat_color, 34)).next_to(
            self.i_hat.get_end(), DOWN, buff=0.15
        )
        j_label = self.backed(self.text("ĵ", self.theme.j_hat_color, 34)).next_to(
            self.j_hat.get_end(), LEFT, buff=0.15
        )
        self.play(FadeIn(i_label), FadeIn(j_label))
        self.say("Two arrows: î is one step right, ĵ is one step up.")

        self.matrix = self.matrix_mobject(n["a"])
        self.matrix_name = self.text("A =", size=30)
        self.panel = self.backed_group(self.matrix_name, self.matrix)
        self.play(FadeIn(self.panel))
        self.add_foreground_mobjects(self.panel)
        first, second = n["map"].columns
        self.say(
            f"A's first column, {point(first)}, is where î will land. "
            f"Its second column, {point(second)}, is where ĵ will land."
        )

        x = n["x"]
        self.x_arrow = self.add_torch_vector(x)
        self.x_label = self.backed(self.text("x", self.theme.highlight_color, 30))
        self.x_label.next_to(self.x_arrow.get_end(), UP + RIGHT, buff=0.05)
        self.play(FadeIn(self.x_label))
        self.say(f"Take x = {point(x)}, which is {fmt(x[0])}·î + {fmt(x[1])}·ĵ.")
        self.play(FadeOut(i_label, j_label, self.x_label))

    def backed_group(self, name: Text, grid: VGroup) -> VGroup:
        """The matrix and its name in the top-right corner, on a dark box."""
        group = VGroup(name, grid).arrange(RIGHT, buff=0.25)
        group.to_corner(UR, buff=0.4)
        return self.backed(group)

    def move(self, n: dict[str, Any]) -> None:
        """Beats 4 to 6: apply A and follow x."""
        self.apply_torch_matrix(n["a"])
        self.say(
            "Apply A. Grid lines stay straight, parallel and evenly spaced. The origin stays put."
        )
        first, second = n["map"].columns
        self.say(f"î landed on {point(first)} and ĵ on {point(second)}, the two columns of A.")

        parts, total = n["sum"].parts, n["sum"].total
        start = [*parts[0].tolist(), 0.0]
        end = [*total.tolist(), 0.0]
        dashed = DashedLine(start, end, color=self.theme.j_hat_color, stroke_width=4)
        dot = Dot(end, color=self.theme.highlight_color)
        label = self.backed(self.text(f"A @ x = {point(n['a_at_x'])}", self.theme.highlight_color))
        label.next_to(dot, RIGHT, buff=0.15)
        self.play(FadeIn(dashed), FadeIn(dot))
        self.play(FadeIn(label))
        x = n["x"]
        self.say(
            f"So x lands on {fmt(x[0])}·{point(first)} + {fmt(x[1])}·{point(second)} "
            f"= {point(total)}. That is A @ x."
        )
        self.mark_poster()
        self.play(FadeOut(dashed, dot, label))
        self.undo_last()

    def show_matrix(self, matrix: torch.Tensor, name: str = "A =") -> None:
        """Swap the matrix in the corner for another one."""
        grid = self.matrix_mobject(matrix)
        name = self.text(name, size=30)
        panel = self.backed_group(name, grid)
        self.remove_foreground_mobjects(self.panel)
        self.play(FadeOut(self.panel), FadeIn(panel))
        self.add_foreground_mobjects(panel)
        self.panel = panel

    def gallery(self, n: dict[str, Any]) -> None:
        """Beat 7: a rotation, a scaling and a projection."""
        rotation, info, angle = n["rotation"]
        self.show_matrix(rotation)
        self.apply_torch_matrix(rotation, path_arc=math.radians(angle))
        self.say(f"A rotation by {fmt(angle)} degrees. det = {fmt(info.det)}: areas stay the same.")
        self.undo_last(path_arc=-math.radians(angle))

        scaling, info = n["scaling"]
        self.show_matrix(scaling)
        self.apply_torch_matrix(scaling)
        self.say(
            f"Scaling: {fmt(scaling[0, 0])} along x and {fmt(scaling[1, 1])} along y. "
            f"det = {fmt(info.det)}, so every area becomes {fmt(info.det)} of its size."
        )
        self.undo_last()

        projection, info = n["projection"]
        self.show_matrix(projection)
        self.apply_torch_matrix(projection)
        self.say("Here both columns lie on one line, so the whole plane collapses onto it.")
        self.say(f"The rank is {info.rank} and det = {fmt(info.det)}: no area is left.")
        self.say(
            f"î and ĵ both land on {point(n['p_i'])}. Two arrows became one point, "
            "so no matrix can undo this."
        )

    def code(self, n: dict[str, Any]) -> None:
        """The same numbers in code."""
        a, x = n["a"].tolist(), n["x"].tolist()
        rows = [
            ("A @ x", point(n["a_at_x"])),
            ("x[0] * A[:, 0] + x[1] * A[:, 1]", point(n["sum"].total)),
            ("layer(x)", f"A @ x + b = {point(n['layer_x'])}"),
        ]
        width = max(len(call) for call, _ in rows)
        code = [
            f"A = torch.tensor({a})",
            f"x = torch.tensor({x})",
            *(f"{call.ljust(width)}  # {note}" for call, note in rows),
        ]
        lines = VGroup(*(Text(line, font="Monospace", font_size=24) for line in code))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        lines.set_color(self.theme.text_color)
        block = self.backed(lines, buff=0.35)
        self.remove_foreground_mobjects(self.panel)
        self.play(FadeOut(self.panel), FadeIn(block, shift=RIGHT * 0.2))
        self.add_foreground_mobjects(block)
        self.say("In code: A @ x is the columns of A, weighted by x and added up.")
        self.wait(1)
