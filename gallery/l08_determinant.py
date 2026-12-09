"""L.08 Determinant and log-determinant.

Goal: det A is the factor by which A scales area (volume in more
dimensions), and its sign says whether A flips the plane over. A matrix
with det 0 squashes the plane flat. Applying B then A scales area by det B
and then by det A, so det(AB) = det A · det B. PyTorch computes det from
an LU factorization, not from the n! sum, and in high dimensions it uses
slogdet, which returns the sign and log|det| so the number can't overflow.

Misunderstanding it corrects: that a small determinant means the matrix is
nearly singular. 0.5·I in 500 dimensions has det 0 in float32, yet it is as
easy to invert as a matrix can be. The size of det grows with the
dimension; it does not measure how close a matrix is to singular.

Steps: the unit square, area 1; A = [[2, 1], [1, 3]] turns it into a
parallelogram of area 5, with ad - bc, the LU product and the eigenvalue
product all giving 5; a reflection, area -1 and the colours flip; B then A,
areas 2 then 10 = 5 · 2; the gradient det A · A⁻ᵀ; a singular matrix that
squashes the square to a line; 2·I and 0.5·I in 500 dimensions, det
overflowing to inf and underflowing to 0, and slogdet giving ±346.57;
logdet in a Gaussian log-likelihood and in normalizing flows.

Design choices: the shaded square is drawn from where î and ĵ are on
screen, and the area readout is torch.linalg.det of those two columns,
computed again every frame, so the readout moves with the picture. The
square is blue while det > 0 and vermilion while det < 0. The singular map
comes last because it can't be undone.

Sources: PyTorch docs for ``torch.linalg.det``, ``torch.linalg.slogdet``,
``torch.logdet``, ``torch.linalg.lu`` and ``torch.linalg.eigvals``.
Encyclopedia entry L.08.

Render it with:

    manim -qm gallery/l08_determinant.py DeterminantFilm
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
    FadeIn,
    FadeOut,
    Polygon,
    Text,
    VGroup,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import TorchLinearMapScene
from manim_torch.core.format import fmt

A = [[2.0, 1.0], [1.0, 3.0]]
FLIP = [[-1.0, 0.0], [0.0, 1.0]]
STRETCH = [[1.0, 0.0], [0.0, 2.0]]
FLAT = [[1.0, 2.0], [0.5, 1.0]]
SIZE = 500


def det(m: Any) -> float:
    """Det as PyTorch computes it, with -0 written as 0."""
    return torch.linalg.det(torch.as_tensor(m, dtype=torch.float32)).item() + 0.0


def l08_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(A)
    p, _, up = torch.linalg.lu(a)
    eig = torch.linalg.eigvals(a).real
    flip, stretch, flat = torch.tensor(FLIP), torch.tensor(STRETCH), torch.tensor(FLAT)
    x = a.clone().requires_grad_()
    torch.linalg.det(x).backward()
    assert x.grad is not None
    big, small = 2 * torch.eye(SIZE), 0.5 * torch.eye(SIZE)
    sign_big, log_big = torch.linalg.slogdet(big)
    sign_small, log_small = torch.linalg.slogdet(small)
    return {
        "a": a,
        "det_a": det(a),
        "ad_bc": (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]).item(),
        "lu_sign": det(p),
        "u_diag": torch.diagonal(up),
        "lu_det": (det(p) * torch.diagonal(up).prod()).item(),
        "eig": eig,
        "eig_product": eig.prod().item(),
        "flip": flip,
        "det_flip": det(flip),
        "stretch": stretch,
        "det_stretch": det(stretch),
        "det_product": det(a @ stretch),
        "flat": flat,
        "det_flat": det(flat),
        "grad": x.grad,
        "grad_formula": bool(torch.allclose(x.grad, det(a) * torch.linalg.inv(a).T)),
        "det_big": torch.linalg.det(big).item(),
        "det_small": torch.linalg.det(small).item(),
        "slog_big": (sign_big.item(), log_big.item()),
        "slog_small": (sign_small.item(), log_small.item()),
        "log_two": SIZE * math.log(2),
        "cond_small": torch.linalg.cond(small).item(),
        "logdet_a": torch.logdet(a).item(),
        "log_five": math.log(det(a)),
        "logdet_flip": torch.logdet(flip).item(),
    }


def vec(t: torch.Tensor) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v) for v in t.tolist()) + ")"


def mat(t: torch.Tensor) -> str:
    """A 2 x 2 matrix as nested lists, each number by fmt."""
    return "[" + ", ".join("[" + ", ".join(fmt(v) for v in row) + "]" for row in t.tolist()) + "]"


class DeterminantFilm(Film, TorchLinearMapScene):
    """The L.08 film: the area a matrix gives the unit square, with its sign."""

    film_id = "l08_determinant"
    title = "L.08  Determinant and log-determinant"

    def construct(self) -> None:
        """Play the film."""
        self.n = l08_numbers()
        self.panel = VGroup()
        self.promise()
        self.unit_square()
        self.scale_by_a()
        self.reflect()
        self.product()
        self.flatten()
        self.high_dimensions()
        self.summary()

    def text(self, words: str, color: str | None = None, size: float = 26) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(words, font=t.font, font_size=size, color=color or t.text_color)

    def code(self, words: str, color: str | None = None, size: float = 22) -> Text:
        """A line of code."""
        return Text(words, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def small(self, words: str, color: str | None = None) -> Text:
        """A line of code in a smaller size, for long lines."""
        return self.code(words, color, 20)

    def card(self, *lines: Text, buff: float = 0.25) -> VGroup:
        """Lines on a dark box in the middle of the screen."""
        group = VGroup(*lines).arrange(DOWN, aligned_edge=LEFT, buff=buff)
        return self.backed(group, buff=0.3)

    def show_card(self, card: VGroup) -> None:
        """Fade a card in and keep it above the plane."""
        self.play(FadeIn(card))
        self.add_foreground_mobjects(card)

    def hide_card(self, card: VGroup) -> None:
        """Fade a card out."""
        self.remove_foreground_mobjects(card)
        self.play(FadeOut(card))

    def show_matrix(self, matrix: torch.Tensor, name: str = "A =") -> None:
        """Swap the matrix in the top-left corner for another one."""
        grid = self.matrix_mobject(matrix)
        label = self.text(name, size=30)
        group = VGroup(label, grid).arrange(RIGHT, buff=0.25)
        group.to_corner(UP + LEFT, buff=0.5).shift(DOWN * 0.45)
        panel = self.backed(group)
        self.remove_foreground_mobjects(self.panel)
        self.play(FadeOut(self.panel), FadeIn(panel))
        self.add_foreground_mobjects(panel)
        self.panel = panel

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        card = self.card(
            self.text("det A is how much A scales area.", size=32),
            self.text(
                "Its sign says whether A flips the plane over.", self.theme.highlight_color, 28
            ),
        )
        self.show_card(card)
        self.say("We watch one square change area, then take the idea to 500 dimensions.")
        self.hide_card(card)

    # The shaded square and its live area.
    def columns(self) -> torch.Tensor:
        """Where î and ĵ are on screen right now, as the columns of a matrix."""
        i_end = self.i_hat.get_end() - self.i_hat.get_start()
        j_end = self.j_hat.get_end() - self.j_hat.get_start()
        return torch.tensor([[i_end[0], j_end[0]], [i_end[1], j_end[1]]], dtype=torch.float32)

    def unit_square(self) -> None:
        """Storyboard 1: the unit square, area 1."""
        t = self.theme

        def square() -> Polygon:
            m = self.columns()
            area = det(m)
            i, j = m[:, 0].numpy(), m[:, 1].numpy()
            o = np.zeros(2)
            corners = [np.append(c, 0) for c in (o, i, i + j, j)]
            color = t.float_color if area >= 0 else t.error_color
            shape = Polygon(*corners, stroke_width=0, fill_color=color, fill_opacity=0.45)
            return shape.set_z_index(-1)

        def readout() -> VGroup:
            area = det(self.columns())
            color = t.text_color if area >= 0 else t.error_color
            words = self.text(f"area = det = {fmt(round(area, 2))}", color, 30)
            words.to_corner(UP + RIGHT, buff=0.5).shift(DOWN * 0.45)
            return self.backed(words)

        self.shade = always_redraw(square)
        self.area = always_redraw(readout)
        self.play(FadeIn(self.shade))
        self.play(FadeIn(self.area))
        self.add_foreground_mobjects(self.area)
        self.say("The square between î and ĵ has area 1. The identity matrix has det 1.")

    def scale_by_a(self) -> None:
        """Storyboard 2: A makes the square a parallelogram of area 5, three ways."""
        n = self.n
        self.show_matrix(n["a"])
        self.apply_torch_matrix(n["a"], run_time=2.5)
        i, j = (vec(n["a"][:, k]) for k in (0, 1))
        self.say(f"Apply A. î goes to {i}, ĵ to {j}. The square becomes a parallelogram.")
        self.mark_poster()
        self.say(
            f"Its area is {fmt(n['det_a'])}. Every shape in the plane grows by that same factor."
        )
        a = n["a"]
        card = self.card(
            self.code(
                f"ad - bc = {fmt(a[0, 0])}·{fmt(a[1, 1])} - {fmt(a[0, 1])}·{fmt(a[1, 0])}"
                f" = {fmt(n['ad_bc'])}"
            ),
            self.code(
                f"LU: diag(U) = ({', '.join(fmt(v) for v in n['u_diag'].tolist())}), "
                f"sign(P) = {fmt(n['lu_sign'])}  →  {fmt(n['lu_det'])}"
            ),
            self.code(
                f"eigenvalues {', '.join(fmt(v) for v in n['eig'].tolist())}  →  product "
                f"{fmt(n['eig_product'])}"
            ),
            self.code(f"torch.linalg.det(A)  # {fmt(n['det_a'])}", self.theme.highlight_color),
        ).to_edge(DOWN, buff=1.0)
        self.show_card(card)
        self.say("For 2 by 2, det is ad - bc. PyTorch doesn't use that formula, though.")
        self.say("It factors A = P L U and multiplies U's diagonal: about n³ steps, not n! terms.")
        self.say("The eigenvalues multiply to det too. All three give the same area.")
        self.hide_card(card)
        self.undo_last(run_time=1.5)

    def reflect(self) -> None:
        """Storyboard 3: a reflection, area -1."""
        n = self.n
        self.show_matrix(n["flip"])
        self.apply_torch_matrix(n["flip"], run_time=2.5)
        self.say(f"Now a mirror. The square keeps its size, but det = {fmt(n['det_flip'])}.")
        self.say(
            "î and ĵ have swapped sides: going from î to ĵ now turns clockwise. "
            "The minus sign records that flip."
        )
        self.undo_last(run_time=1.5)

    def product(self) -> None:
        """Storyboard 5: B then A scales area by det B, then by det A."""
        n = self.n
        self.show_matrix(n["stretch"], "B =")
        self.apply_torch_matrix(n["stretch"], run_time=2)
        self.say(f"First B, which stretches upward: area {fmt(n['det_stretch'])}.")
        self.show_matrix(n["a"])
        self.apply_torch_matrix(n["a"], run_time=2.5)
        self.say(
            f"Then A scales that area by {fmt(n['det_a'])}: "
            f"{fmt(n['det_stretch'])} × {fmt(n['det_a'])} = {fmt(n['det_product'])}."
        )
        card = self.card(
            self.code(f"det(A @ B)  # {fmt(n['det_product'])}"),
            self.code(f"det(A) * det(B)  # {fmt(n['det_a'] * n['det_stretch'])}"),
        ).to_edge(DOWN, buff=1.0)
        self.show_card(card)
        self.say("So det(AB) = det A · det B. Areas scale one after the other.")
        self.hide_card(card)
        self.undo_last(run_time=1.5)
        self.undo_last(run_time=1.5)

        g = n["grad"]
        card = self.card(
            self.code("A.requires_grad_(); torch.linalg.det(A).backward()"),
            self.code(f"A.grad  # {mat(g)}", self.theme.gradient_color),
            self.code(f"allclose(A.grad, det(A) * inv(A).T)  # {n['grad_formula']}"),
        ).to_edge(DOWN, buff=1.0)
        self.show_card(card)
        self.say("autograd gives the gradient of det: det A times the inverse transpose of A.")
        self.say("It only exists while det isn't 0, which is the next case.")
        self.hide_card(card)

    def flatten(self) -> None:
        """Storyboard 4: a singular matrix squashes the square to a line."""
        n = self.n
        self.show_matrix(n["flat"])
        self.apply_torch_matrix(n["flat"], run_time=2.5)
        self.say(
            f"Here ĵ lands on twice î. Both columns lie on one line: det = {fmt(n['det_flat'])}."
        )
        self.say("The whole plane is squashed onto that line. No area is left, so no way back.")

    def high_dimensions(self) -> None:
        """Storyboard 6: 500 dimensions, where det overflows and underflows."""
        n, t = self.n, self.theme
        sb, lb = n["slog_big"]
        ss, ls = n["slog_small"]
        card = self.card(
            self.small(
                f"torch.linalg.det(2 * torch.eye({SIZE}))    # {fmt(n['det_big'])}", t.error_color
            ),
            self.small(
                f"torch.linalg.slogdet(2 * torch.eye({SIZE}))  # sign {fmt(sb)}, log|det| {fmt(lb)}"
            ),
            self.small(f"{SIZE} · log 2 = {fmt(n['log_two'])}"),
            self.small(
                f"torch.linalg.det(0.5 * torch.eye({SIZE}))  # {fmt(n['det_small'])}", t.error_color
            ),
            self.small(
                f"torch.linalg.slogdet(0.5 * torch.eye({SIZE}))  "
                f"# sign {fmt(ss)}, log|det| {fmt(ls)}"
            ),
            self.small(
                f"torch.linalg.cond(0.5 * torch.eye({SIZE}))  # {fmt(n['cond_small'])}",
                t.highlight_color,
            ),
        ).move_to(DOWN * 0.3)
        self.remove_foreground_mobjects(self.panel, self.area)
        self.play(
            FadeOut(self.panel),
            FadeOut(self.area),
            FadeOut(self.shade),
            FadeOut(self.plane),
            FadeOut(self.i_hat),
            FadeOut(self.j_hat),
        )
        lines = card[1]
        self.play(FadeIn(card[0]))
        self.add_foreground_mobjects(card[0])
        for k in (0, 1, 2):
            self.play(FadeIn(lines[k]))
            self.add_foreground_mobjects(lines[k])
            if k == 0:
                self.say(
                    f"Now {SIZE} dimensions. Doubling every axis multiplies volume by 2^{SIZE}."
                )
                self.say("That is far past float32's largest number, so det overflows to inf.")
            elif k == 1:
                self.say("slogdet returns the sign and log|det| instead. The log is easy to store.")
            else:
                self.say(f"And it is right: {SIZE} · log 2 = {fmt(n['log_two'])}.")
        for k in (3, 4, 5):
            self.play(FadeIn(lines[k]))
            self.add_foreground_mobjects(lines[k])
            if k == 3:
                self.say("Halving every axis underflows the other way: det comes out as exactly 0.")
            elif k == 4:
                self.say("slogdet still knows the volume: log|det| is minus the same number.")
            else:
                self.say(
                    f"And 0.5·I is as easy to invert as any matrix: its condition number is "
                    f"{fmt(n['cond_small'])}."
                )
        self.say(
            "So a tiny det does not mean nearly singular. det grows and shrinks with the size."
        )
        self.hide_card(card)

        card = self.card(
            self.code(f"torch.logdet(A)  # {fmt(n['logdet_a'])} = log {fmt(n['det_a'])}"),
            self.code(
                f"torch.logdet(M)  # M = {mat(n['flip'])}, det {fmt(n['det_flip'])}: "
                f"{fmt(n['logdet_flip'])}",
                t.error_color,
            ),
            self.text("Gaussian log-likelihood: -½ log det Σ - ...", size=24),
            self.text("normalizing flows: log p(x) = log p(z) + log |det J|", size=24),
        ).move_to(DOWN * 0.3)
        self.show_card(card)
        self.say("torch.logdet is log det for matrices with det > 0, such as a covariance Σ.")
        self.say(
            "A negative det has no real log, so logdet gives nan. slogdet keeps the sign apart."
        )
        self.say("Gaussian likelihoods and normalizing flows add up log-determinants like these.")
        self.hide_card(card)

    def summary(self) -> None:
        """The last card."""
        card = self.card(
            self.text("|det A| is the factor A scales area and volume by", size=26),
            self.text("det < 0: the plane is flipped; det = 0: squashed flat", size=26),
            self.text("det(AB) = det A · det B", size=26),
            self.text("PyTorch uses LU; slogdet keeps big dimensions finite", size=26),
            self.text("a tiny det does not mean nearly singular", self.theme.highlight_color, 26),
            buff=0.32,
        )
        self.play(FadeIn(card[0]), Write(card[1]), run_time=2.5)
        self.add_foreground_mobjects(card)
        self.say("Areas, flips and log-volumes: one number, read off one factorization.")
        self.wait(1)
