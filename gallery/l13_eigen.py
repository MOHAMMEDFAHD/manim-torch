"""L.13 Eigenvalues and eigenvectors.

Goal: most vectors turn off their own line when a matrix moves the plane. An
eigenvector stays on its line and is only stretched, by its eigenvalue. A
symmetric matrix has two real ones at right angles (torch.linalg.eigh); a
rotation has none, and its eigenvalues are complex.

Misunderstanding it corrects: that an eigenvector is one particular arrow. It
is a direction: any nonzero multiple, the opposite arrow included, works as
well, and eigh only picks length 1 and a sign.

Steps: a fan of unit arrows; apply A and find the two that stay; A as a plain
stretch along them, with trace and determinant; one direction, any length or
sign; A applied again and again pulls every arrow onto the largest-λ line,
which is power iteration and why gradients explode or vanish in an RNN; a
rotation with complex eigenvalues; a shear with a repeated eigenvalue but one
direction; the unstable gradient of eigh when eigenvalues are close.

Sources: PyTorch docs for ``torch.linalg.eigh``, ``torch.linalg.eig``,
``torch.linalg.eigvals``, ``torch.linalg.matrix_power`` and the gradient
notes on ``eigh``. Encyclopedia entry L.13.

Render it with:

    manim -qm gallery/l13_eigen.py EigenFilm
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
    Axes,
    Circle,
    DashedLine,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    Text,
    VGroup,
)

from _film import Film
from manim_torch import TorchLinearMapScene
from manim_torch.core.eigen import eigen_2d, stays_on_line, unit_fan
from manim_torch.core.format import fmt
from manim_torch.core.linear_map import linear_map_2d

A = [[2.0, 1.0], [1.0, 2.0]]
ROTATION = [[0.0, -1.0], [1.0, 0.0]]
FAN = 16
GAPS = (0.2, 0.02, 0.002)
SHEAR = [[1.0, 1.0], [0.0, 1.0]]
POWERS = 3
STEPS = 50
GROWTH = (1.1, 0.9)


def point(v: torch.Tensor) -> str:
    """A 2-vector written as (a, b), with fmt for each number."""
    return f"({fmt(v[0])}, {fmt(v[1])})"


def gradient_size(gap: float) -> float:
    """How big the gradient of an eigenvector gets when two eigenvalues are ``gap`` apart.

    The matrix is ``[[1, gap/2], [gap/2, 1]]``, whose eigenvalues are
    ``1 - gap/2`` and ``1 + gap/2``. The size is the norm of the gradient of
    one entry of the first eigenvector, from autograd through ``eigh``.
    """
    half = gap / 2
    a = torch.tensor([[1.0, half], [half, 1.0]], dtype=torch.float64, requires_grad=True)
    _, vectors = torch.linalg.eigh(a)
    (grad,) = torch.autograd.grad(vectors[0, 0], a)
    return float(torch.linalg.matrix_norm(grad))


def l13_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(A)
    rotation = torch.tensor(ROTATION)
    eigen = eigen_2d(a)
    assert eigen.vectors is not None
    a64 = linear_map_2d(a).matrix
    fan = unit_fan(FAN)
    turn = linear_map_2d(rotation).matrix
    q = eigen.vectors[:, 1].to(torch.float32)
    lam = eigen.values[1].item()
    shear = torch.tensor(SHEAR)
    shear_values, shear_vectors = torch.linalg.eig(shear)
    top = float(eigen.values.max())
    scaled = a / top
    start = fan[1].to(scaled.dtype)
    walk = [torch.linalg.matrix_power(scaled, k) @ start for k in range(POWERS + 1)]
    return {
        "q": q,
        "lam": lam,
        "minus_q": a @ (-q),
        "lam_minus_q": lam * (-q),
        "two_q": a @ (2 * q),
        "scaled": scaled,
        "top": top,
        "walk": walk,
        "walk_angles": [math.degrees(math.atan2(v[1].item(), v[0].item())) for v in walk],
        "growth": [(g, (torch.tensor(g) ** STEPS).item()) for g in GROWTH],
        "shear": shear,
        "shear_values": shear_values,
        "shear_vectors": shear_vectors,
        "shear_vectors_det": abs(torch.linalg.det(shear_vectors).item()),
        "shear_stay": [k for k in range(FAN) if stays_on_line(shear, fan[k])],
        "a": a,
        "eigen": eigen,
        "fan": fan,
        "stay": [k for k in range(FAN) if stays_on_line(a, fan[k])],
        "diagonal": eigen.vectors.T @ a64 @ eigen.vectors,
        "trace": torch.trace(a64),
        "det": torch.linalg.det(a64),
        "rotation": rotation,
        "rotation_angle": math.degrees(torch.atan2(turn[1, 0], turn[0, 0]).item()),
        "rotation_eigen": eigen_2d(rotation),
        "rotation_stay": [k for k in range(FAN) if stays_on_line(rotation, fan[k])],
        "gaps": [(gap, gradient_size(gap)) for gap in GAPS],
    }


class EigenFilm(Film, TorchLinearMapScene):
    """The L.13 film: the arrows a matrix keeps on their lines."""

    film_id = "l13_eigen"
    title = "L.13  Eigenvalues and eigenvectors"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("show_basis_vectors", False)
        super().__init__(**kwargs)

    def construct(self) -> None:
        """Play the film."""
        n = l13_numbers()
        self.promise()
        self.fan(n)
        self.stretch(n)
        self.powers(n)
        self.rotate(n)
        self.shear(n)
        self.unstable(n)
        self.code(n)

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.text("A matrix turns most arrows off their line.", size=32),
            self.text(
                "Eigenvectors stay on theirs, only stretched by λ.", self.theme.highlight_color, 28
            ),
        ).arrange(DOWN, buff=0.35)
        card = self.backed(lines)
        self.play(FadeIn(card))
        self.add_foreground_mobjects(card)
        self.say("We find them by watching which arrows keep their direction.")
        self.remove_foreground_mobjects(card)
        self.play(FadeOut(card))

    def note(self, *lines: str) -> VGroup:
        """A few lines on a dark box, top left under the title."""
        group = VGroup(*(self.text(line, size=24) for line in lines))
        group.arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        group.to_corner(UP + LEFT, buff=0.6).shift(DOWN * 0.5)
        return self.backed(group)

    def show_note(self, *lines: str) -> VGroup:
        """Fade in a note and keep it in front of the plane."""
        box = self.note(*lines)
        self.play(FadeIn(box))
        self.add_foreground_mobjects(box)
        return box

    def hide_note(self, box: VGroup) -> None:
        """Fade a note out."""
        self.remove_foreground_mobjects(box)
        self.play(FadeOut(box))

    def powers(self, n: dict[str, Any]) -> None:
        """A applied again and again: every arrow turns toward the top eigenvector."""
        top = n["top"]
        self.set_panel(f"A / {fmt(top)} =", n["scaled"])
        marked = self.arrows[1]
        # The grid squeezes into a band; dim it so the arrows stay readable.
        self.play(
            marked.animate.set_color(self.theme.highlight_color),
            self.plane.animate.set_stroke(opacity=0.25),
        )
        self.say(
            f"Apply A again and again. Dividing by {fmt(top)} each time keeps the plane in view."
        )
        for k in range(1, POWERS + 1):
            self.apply_torch_matrix(n["scaled"], run_time=1.5)
            if k == 1:
                self.say(
                    f"Along the λ = {fmt(top)} line arrows keep their length; "
                    "along the other they shrink to a third."
                )
        angles = ", ".join(fmt(a) for a in n["walk_angles"])
        self.say(f"The marked arrow's angle goes {angles} degrees: toward the 45° line.")
        self.say("Every arrow ends up on the largest-λ line. That is power iteration.")
        (g_up, up), (g_down, down) = n["growth"]
        box = self.show_note(
            f"{fmt(g_up)} ** {STEPS} = {fmt(up)}",
            f"{fmt(g_down)} ** {STEPS} = {fmt(down)}",
        )
        self.say("An RNN multiplies by the same weights at every step.")
        self.say(f"Over {STEPS} steps, λ = {fmt(g_up)} grows a vector {fmt(up)} times.")
        self.say(f"λ = {fmt(g_down)} shrinks to {fmt(down)}: exploding and vanishing gradients.")
        self.hide_note(box)
        self.play(marked.animate.set_color(self.theme.muted_text_color))
        for _ in range(POWERS):
            self.undo_last(run_time=0.8)
        self.play(self.plane.animate.set_stroke(opacity=1))

    def shear(self, n: dict[str, Any]) -> None:
        """Edge case: a repeated eigenvalue with only one direction."""
        self.set_panel("S =", n["shear"])
        self.apply_torch_matrix(n["shear"])
        stayers = [self.arrows[k] for k in n["shear_stay"]]
        self.play(*(a.animate.set_color(self.theme.highlight_color) for a in stayers))
        values = n["shear_values"]
        self.say(
            f"A shear. Its eigenvalues are {fmt(values[0].real)} and {fmt(values[1].real)}, "
            "the same number twice."
        )
        box = self.show_note(
            "torch.linalg.eig(S)",
            f"det of the two eigenvectors: {fmt(n['shear_vectors_det'])}",
        )
        self.say(f"Yet only {len(stayers)} arrows, on one line, stay put.")
        self.say("The two eigenvectors eig returns are almost the same arrow.")
        self.say("A repeated eigenvalue can leave you one direction short.")
        self.hide_note(box)
        self.play(*(a.animate.set_color(self.theme.muted_text_color) for a in stayers))
        self.undo_last()

    def text(self, words: str, color: str | None = None, size: float = 26) -> Text:
        """A label in the theme's font."""
        return Text(
            words, font=self.theme.font, font_size=size, color=color or self.theme.text_color
        )

    def set_panel(self, name: str, matrix: torch.Tensor) -> None:
        """Show ``name = matrix`` in the top-right corner, in front of the plane."""
        grid = self.matrix_mobject(matrix)
        group = VGroup(self.text(name, size=30), grid).arrange(RIGHT, buff=0.25)
        panel = self.backed(group.to_corner(UR, buff=0.4))
        old = getattr(self, "panel", None)
        if old is None:
            self.play(FadeIn(panel))
        else:
            self.remove_foreground_mobjects(old)
            self.play(FadeOut(old), FadeIn(panel))
        self.add_foreground_mobjects(panel)
        self.panel = panel

    def fan(self, n: dict[str, Any]) -> None:
        """Beat 1: arrows around the unit circle."""
        circle = DashedVMobject(Circle(radius=1, color=self.theme.muted_text_color), num_dashes=40)
        self.add_transformable_mobject(circle)
        self.arrows = [
            self.add_torch_vector(v, color=self.theme.muted_text_color, animate=False)
            for v in n["fan"]
        ]
        self.play(FadeIn(circle), *(FadeIn(a) for a in self.arrows))
        self.say(f"{FAN} arrows of length 1, spread around a circle.")

    def stretch(self, n: dict[str, Any]) -> None:
        """Beats 2 to 4: apply A, find the arrows that stay, and the diagonal form."""
        self.set_panel("A =", n["a"])
        self.apply_torch_matrix(n["a"])
        self.say("Apply A. The circle becomes an ellipse, and most arrows turn off their own line.")

        lines = self.show_eigenvectors(n["a"])
        stayers = [self.arrows[k] for k in n["stay"]]
        self.play(
            FadeIn(lines.spans), *(a.animate.set_color(self.theme.highlight_color) for a in stayers)
        )
        self.add_foreground_mobjects(lines.labels)
        self.play(FadeIn(lines.labels))
        eigen = n["eigen"]
        self.say(
            f"{len(stayers)} arrows stayed on their lines. "
            "Those lines are the eigenvector directions of A."
        )
        self.mark_poster()
        q, w = eigen.vectors, eigen.values
        self.say(f"Along {point(q[:, 1])}, A stretches every arrow by λ = {fmt(w[1])}.")
        self.say(
            f"Along {point(q[:, 0])} the stretch is λ = {fmt(w[0])}, so those arrows don't change."
        )

        box = self.show_note(
            f"A @ (−q) = {point(n['minus_q'])} = {fmt(n['lam'])} · (−q)",
            f"A @ (2q) = {point(n['two_q'])}",
        )
        self.say("An eigenvector is a direction, not one arrow. −q and 2q work just as well.")
        self.say("eigh picks length 1 and some sign. Another library may pick the other sign.")
        self.hide_note(box)

        self.set_panel("Qᵀ A Q =", torch.diag(w))
        self.say("Measured along those two directions, A is only a stretch.")
        self.say(f"Qᵀ A Q = diag({fmt(w[0])}, {fmt(w[1])}), up to rounding.")
        self.say(
            f"The λs add up to the trace, {fmt(w[0])} + {fmt(w[1])} = {fmt(n['trace'])}, "
            f"and multiply to the determinant, {fmt(w[0])} × {fmt(w[1])} = {fmt(n['det'])}."
        )
        self.remove_foreground_mobjects(lines.labels)
        self.play(
            FadeOut(lines), *(a.animate.set_color(self.theme.muted_text_color) for a in stayers)
        )
        self.undo_last()

    def rotate(self, n: dict[str, Any]) -> None:
        """Beat 5: a rotation keeps no arrow on its line."""
        self.set_panel("R =", n["rotation"])
        # Follow one arrow: the fan as a whole looks the same after a quarter turn.
        marked = self.arrows[1]
        own = n["fan"][1].tolist()
        own_line = DashedLine(
            [-7 * own[0], -7 * own[1], 0.0],
            [7 * own[0], 7 * own[1], 0.0],
            color=self.theme.highlight_color,
            stroke_width=3,
        )
        self.play(FadeIn(own_line), marked.animate.set_color(self.theme.highlight_color))
        self.say("Now follow one arrow and the line it starts on.")
        angle = n["rotation_angle"]
        self.apply_torch_matrix(n["rotation"], path_arc=math.radians(angle))
        self.say(
            f"A rotation by {fmt(angle)} degrees turns it off its line, "
            f"and the same happens to all {FAN} arrows."
        )
        self.play(FadeOut(own_line), marked.animate.set_color(self.theme.muted_text_color))

        values = n["rotation_eigen"].values
        axes = Axes(
            x_range=[-1.5, 1.5, 1],
            y_range=[-1.5, 1.5, 1],
            x_length=2.4,
            y_length=2.4,
            axis_config={"color": self.theme.stroke_color, "include_tip": False},
        )
        dots, labels = VGroup(), VGroup()
        for value in values:
            spot = axes.c2p(value.real.item(), value.imag.item())
            dots.add(Dot(spot, color=self.theme.highlight_color))
            labels.add(
                self.text(fmt(value), self.theme.highlight_color, 22).next_to(
                    spot, RIGHT, buff=0.12
                )
            )
        names = VGroup(
            self.text("real", self.theme.muted_text_color, 18).next_to(
                axes.x_axis.get_right(), DOWN + LEFT, buff=0.1
            ),
            self.text("imaginary", self.theme.muted_text_color, 18).next_to(
                axes.y_axis, UP, buff=0.1
            ),
        )
        inset = self.backed(VGroup(axes, dots, labels, names), buff=0.2)
        inset.next_to(self.panel, DOWN, buff=0.3).align_to(self.panel, RIGHT)
        self.add_foreground_mobjects(inset)
        self.play(FadeIn(inset))
        self.say(
            f"Its eigenvalues are complex, {fmt(values[0])} and {fmt(values[1])}, "
            "so no real vector can stay on its line."
        )
        self.remove_foreground_mobjects(inset)
        self.play(FadeOut(inset))
        self.undo_last(path_arc=-math.radians(angle))

    def unstable(self, n: dict[str, Any]) -> None:
        """Beat 6: eigenvector gradients grow when eigenvalues get close."""
        muted = self.theme.muted_text_color
        cells = VGroup(
            self.text("eigenvalue gap", muted, 24), self.text("gradient size", muted, 24)
        )
        for gap, size in n["gaps"]:
            cells.add(self.text(fmt(gap), size=24), self.text(fmt(size), size=24))
        rows = cells.arrange_in_grid(cols=2, buff=(0.8, 0.25), col_alignments="rr")
        table = self.backed(rows, buff=0.3).move_to(LEFT * 3.6 + UP * 1.8)
        self.add_foreground_mobjects(table)
        self.play(FadeIn(table))
        (g0, s0), (g1, s1) = n["gaps"][0], n["gaps"][-1]
        self.say(
            "A warning for training: the gradient of eigh divides by the gap between eigenvalues."
        )
        self.say(
            f"With a gap of {fmt(g0)} an eigenvector's gradient is {fmt(s0)}. "
            f"With a gap of {fmt(g1)} it is {fmt(s1)}."
        )
        self.remove_foreground_mobjects(table)
        self.play(FadeOut(table))

    def code(self, n: dict[str, Any]) -> None:
        """The same numbers in code."""
        w = n["eigen"].values
        r = n["rotation_eigen"].values
        code = [
            f"A = torch.tensor({n['a'].tolist()})",
            f"w, Q = torch.linalg.eigh(A)   # w = ({fmt(w[0])}, {fmt(w[1])})",
            f"R = torch.tensor({n['rotation'].tolist()})",
            f"torch.linalg.eigvals(R)       # ({fmt(r[0])}, {fmt(r[1])})",
        ]
        lines = VGroup(*(Text(line, font="Monospace", font_size=24) for line in code))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.3).set_color(self.theme.text_color)
        block = self.backed(lines, buff=0.35)
        self.remove_foreground_mobjects(self.panel)
        self.play(FadeOut(self.panel), FadeIn(block, shift=RIGHT * 0.2))
        self.add_foreground_mobjects(block)
        self.say(
            "eigh for symmetric matrices gives real λs in order. eigvals works for any matrix."
        )
        self.wait(1)
