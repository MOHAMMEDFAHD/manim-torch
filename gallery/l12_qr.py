"""L.12 QR factorization.

Goal: A = QR splits a matrix into orthonormal directions Q and an upper
triangle R that says how much of each direction every column uses.
Gram-Schmidt shows the idea: each column loses its shadows on the
directions found so far, and what remains, normalised, is the next
direction. The shadow lengths fill R.

Misunderstanding it corrects: that PyTorch computes QR by Gram-Schmidt.
It uses Householder reflections. Classical Gram-Schmidt, run on a badly
conditioned matrix, returns a Q that is not orthogonal at all; Householder
stays orthogonal to the last digit. The reflections are also why
torch.linalg.qr can return columns with the opposite sign: Q is unique only
up to the signs of its columns.

Steps: three skewed columns in 3-D; q1 = a1 / |a1|; a2 minus its shadow
on q1 gives q2; a3 minus two shadows gives q3; R filled in from the shadow
lengths, with QᵀQ = I and QR = A checked; a Householder mirror sending a1
to (-|a1|, 0, 0), which explains the signs PyTorch returns; Gram-Schmidt
against Householder on the 10 x 10 Hilbert matrix; the code, the three
modes, and orthogonal initialisation.

Design choices: columns of A are blue, the directions q are white, shadows
(projections) yellow, and what is left after removing them is dashed. The
3-D view is a fixed slanted projection with a floor grid for depth, so every
frame is the same on every run.

Limits: a slanted view can make two arrows look closer than they are; the
numbers on the right are the exact values.

Sources: PyTorch docs for ``torch.linalg.qr``, ``torch.geqrf``,
``torch.linalg.householder_product`` and ``torch.nn.init.orthogonal_``;
Trefethen and Bau, Numerical Linear Algebra, lectures 7 to 10.
Encyclopedia entry L.12.

Render it with:

    manim -qm gallery/l12_qr.py QRFilm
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
    FadeIn,
    FadeOut,
    Line,
    Polygon,
    Text,
    Transform,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

A_VALUES = [[2.0, 1.0, 1.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]]
HILBERT = 10
SEED = 0
AZIMUTH, ELEVATION = math.radians(-60), math.radians(18)
ORIGIN3 = np.array([-4.6, -1.2, 0.0])  # where the 3-D origin sits on screen
SCALE = 1.4


def gram_schmidt(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Classical Gram-Schmidt: Q with orthonormal columns and upper-triangular R."""
    n = a.shape[1]
    q, r = torch.zeros_like(a), torch.zeros(n, n, dtype=a.dtype)
    for k in range(n):
        v = a[:, k].clone()
        for j in range(k):
            r[j, k] = q[:, j] @ a[:, k]
            v = v - r[j, k] * q[:, j]
        r[k, k] = v.norm()
        q[:, k] = v / r[k, k]
    return q, r


def l12_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(A_VALUES, dtype=torch.float64)
    q, r = gram_schmidt(a)
    tq, tr = torch.linalg.qr(a)
    signs = torch.sign(torch.diag(tr))
    eye = torch.eye(3, dtype=torch.float64)

    reflectors, tau = torch.geqrf(a)
    a1 = a[:, 0]
    target = -torch.sign(a1[0]) * a1.norm() * eye[0]
    v = a1 - target
    mirror = eye - 2 * torch.outer(v, v) / (v @ v)

    n = HILBERT
    hilbert = 1 / (torch.arange(n)[:, None] + torch.arange(n)[None, :] + 1.0).double()
    q_gs, _ = gram_schmidt(hilbert)
    q_hh, _ = torch.linalg.qr(hilbert)
    i_n = torch.eye(n, dtype=torch.float64)

    b = torch.randn(5, 3, generator=torch.Generator().manual_seed(SEED))
    modes = {
        m: [tuple(t.shape) for t in torch.linalg.qr(b, mode=m)]
        for m in ("reduced", "complete", "r")
    }
    w = torch.empty(4, 4)
    torch.nn.init.orthogonal_(w, generator=torch.Generator().manual_seed(SEED))
    return {
        "a": a,
        "q": q,
        "r": r,
        "orthonormal": bool(torch.allclose(q.T @ q, eye)),
        "rebuilds": bool(torch.allclose(q @ r, a)),
        "torch_q": tq,
        "torch_r": tr,
        "signs": signs.tolist(),
        "same_up_to_signs": bool(
            torch.allclose(tq * signs, q) and torch.allclose(signs[:, None] * tr, r)
        ),
        "rebuilt_q": bool(torch.allclose(torch.linalg.householder_product(reflectors, tau), tq)),
        "reflected": (mirror @ a1).tolist(),
        "mirror_normal": v.tolist(),
        "mirror_is_orthogonal": bool(torch.allclose(mirror @ mirror.T, eye)),
        "cond": torch.linalg.cond(hilbert).item(),
        "loss_gs": (q_gs.T @ q_gs - i_n).abs().max().item(),
        "loss_hh": (q_hh.T @ q_hh - i_n).abs().max().item(),
        "modes": modes,
        "orthogonal_init": bool(torch.allclose(w.T @ w, torch.eye(4), atol=1e-6)),
    }


def at(p: Any) -> np.ndarray:
    """A 3-D point (x, y, z) on screen, in a fixed slanted view."""
    x, y, z = (float(c) for c in p)
    ca, sa = math.cos(AZIMUTH), math.sin(AZIMUTH)
    ce, se = math.cos(ELEVATION), math.sin(ELEVATION)
    across = x * ca - y * sa
    depth = x * sa + y * ca
    up = z * ce + depth * se
    return ORIGIN3 + SCALE * np.array([across, up, 0.0])


class QRFilm(Film):
    """The L.12 film: Gram-Schmidt in 3-D, then the Householder mirror."""

    film_id = "l12_qr"
    title = "L.12  QR factorization"

    def construct(self) -> None:
        """Play the film."""
        self.n = l12_numbers()
        self.theme = get_theme()
        self.promise()
        self.columns()
        self.gram_schmidt_steps()
        self.assemble()
        self.householder()
        self.stability()
        self.code_beat()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def arrow(self, start: Any, end: Any, color: str, width: float = 5) -> Arrow:
        """A 3-D arrow drawn in the slanted view."""
        return Arrow(
            at(start),
            at(end),
            buff=0,
            color=color,
            stroke_width=width,
            max_tip_length_to_length_ratio=0.12,
            tip_length=0.2,
        )

    def tag(self, text: str, point: Any, color: str, direction: Any = RIGHT) -> Text:
        """A label next to a 3-D point."""
        return self.mono(text, 22, color).next_to(at(point), direction, buff=0.1)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def stage(self) -> VGroup:
        """Axes and a floor grid, so the 3-D view has depth."""
        t = self.theme
        floor = VGroup()
        for k in range(4):
            floor.add(
                Line(
                    at((k, 0, 0)),
                    at((k, 3, 0)),
                    color=t.stroke_color,
                    stroke_width=1,
                    stroke_opacity=0.25,
                )
            )
            floor.add(
                Line(
                    at((0, k, 0)),
                    at((3, k, 0)),
                    color=t.stroke_color,
                    stroke_width=1,
                    stroke_opacity=0.25,
                )
            )
        axes = VGroup(
            *(
                Line(at((0, 0, 0)), at(end), color=t.stroke_color, stroke_width=2)
                for end in ((2.8, 0, 0), (0, 2.8, 0), (0, 0, 2.6))
            )
        )
        names = VGroup(
            self.mono("x", 18, t.muted_text_color).next_to(at((2.8, 0, 0)), DOWN, buff=0.08),
            self.mono("y", 18, t.muted_text_color).next_to(at((0, 2.8, 0)), RIGHT, buff=0.08),
            self.mono("z", 18, t.muted_text_color).next_to(at((0, 0, 2.6)), UP, buff=0.08),
        )
        return VGroup(floor, axes, names)

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A = QR: straight directions, and how much of each.", 30),
            self.words(
                "Gram-Schmidt explains it. Householder is what PyTorch runs.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("QR turns any set of columns into right angles, and keeps a record of how.")
        self.play(FadeOut(lines))

    # 1. The columns.
    def columns(self) -> None:
        """Storyboard 1: three skewed arrows in 3-D."""
        n, t = self.n, self.theme
        blue = t.forward_color
        self.scene_3d = self.stage()
        cols = n["a"].T.tolist()
        self.a_arrows = VGroup(*(self.arrow((0, 0, 0), c, blue) for c in cols))
        sides = (DOWN + RIGHT, RIGHT, UP)
        self.a_tags = VGroup(
            *(self.tag(f"a{k + 1}", c, blue, sides[k]) for k, c in enumerate(cols))
        )
        matrix = BracketMatrix(n["a"], color=blue, font_size=24)
        label = self.mono("A =", 26).next_to(matrix, LEFT, buff=0.25)
        self.a_card = VGroup(label, matrix).move_to(RIGHT * 3.4 + UP * 1.6)
        self.play(FadeIn(self.scene_3d))
        self.play(Create(self.a_arrows), FadeIn(self.a_tags), FadeIn(self.a_card))
        self.say("A has three columns: three arrows in 3-D, leaning on each other.")
        self.say("They point in independent directions, but not at right angles.")

    # 2 to 4. Gram-Schmidt.
    def gram_schmidt_steps(self) -> None:
        """Storyboard 2 to 4: remove the shadows, normalise what is left."""
        n, t = self.n, self.theme
        yellow, white = t.highlight_color, t.text_color
        q = n["q"].T.tolist()
        r = n["r"]
        cols = n["a"].T.tolist()
        self.q_arrows = VGroup()
        notes = VGroup()

        def note(text: str, color: str = white) -> Text:
            line = self.mono(text, 20, color)
            if notes:
                line.next_to(notes[-1], DOWN, aligned_edge=LEFT, buff=0.22)
            else:
                line.move_to(RIGHT * 0.7 + UP * 0.1, aligned_edge=LEFT)
            notes.add(line)
            return line

        # q1
        q1 = self.arrow((0, 0, 0), q[0], white, 7)
        q1_tag = self.tag("q1", q[0], white, LEFT)
        line = note(f"q1 = a1 / |a1|,   |a1| = {fmt(r[0, 0].item())}")
        self.play(
            self.a_arrows[0].animate.set_opacity(0.35), Create(q1), FadeIn(q1_tag), FadeIn(line)
        )
        self.say(f"Step 1: q1 is a1 shrunk to length 1. a1 is {fmt(r[0, 0].item())} long.")
        self.q_arrows.add(q1)

        # q2
        shadow = r[0, 1].item()
        foot = [shadow * c for c in q[0]]
        proj = self.arrow((0, 0, 0), foot, yellow, 6)
        drop = DashedLine(at(cols[1]), at(foot), color=yellow, stroke_width=3)
        line = note(f"shadow of a2 on q1: q1 · a2 = {fmt(shadow)}", yellow)
        self.play(Create(drop), Create(proj), FadeIn(line))
        self.say(
            f"Step 2: a2 casts a shadow on q1, {fmt(shadow)} long. That part of a2 is not new."
        )
        rest = DashedLine(at(foot), at(cols[1]), color=t.muted_text_color, stroke_width=3)
        q2 = self.arrow((0, 0, 0), q[1], white, 7)
        q2_tag = self.tag("q2", q[1], white, RIGHT)
        line = note(f"q2 = (a2 - {fmt(shadow)} q1) / {fmt(r[1, 1].item())}")
        self.play(Create(rest), FadeIn(line))
        self.say("Take the shadow away. What is left is at right angles to q1.")
        self.play(
            FadeOut(proj),
            FadeOut(drop),
            FadeOut(rest),
            self.a_arrows[1].animate.set_opacity(0.35),
            Create(q2),
            FadeIn(q2_tag),
        )
        self.say(f"Its length is {fmt(r[1, 1].item())}. Shrink it to length 1 and it is q2.")
        self.q_arrows.add(q2)

        # q3
        s1, s2 = r[0, 2].item(), r[1, 2].item()
        foot1 = [s1 * c for c in q[0]]
        foot2 = [s1 * a + s2 * b for a, b in zip(q[0], q[1], strict=True)]
        p1 = self.arrow((0, 0, 0), foot1, yellow, 6)
        p2 = self.arrow(foot1, foot2, yellow, 6)
        line = note(f"a3 shadows: {fmt(s1)} on q1, {fmt(s2)} on q2", yellow)
        self.play(Create(p1), Create(p2), FadeIn(line))
        self.say(f"Step 3: a3 has two shadows, {fmt(s1)} on q1 and {fmt(s2)} on q2.")
        rest = DashedLine(at(foot2), at(cols[2]), color=t.muted_text_color, stroke_width=3)
        q3 = self.arrow((0, 0, 0), q[2], white, 7)
        q3_tag = self.tag("q3", q[2], white, LEFT)
        line = note(f"what is left: {fmt(r[2, 2].item())} long, so q3")
        self.play(Create(rest), FadeIn(line))
        self.play(
            FadeOut(p1),
            FadeOut(p2),
            FadeOut(rest),
            self.a_arrows[2].animate.set_opacity(0.35),
            Create(q3),
            FadeIn(q3_tag),
        )
        self.say(f"Remove both. {fmt(r[2, 2].item())} is left over: normalised, that is q3.")
        self.say("Three directions, each at right angles to the others.")
        self.q_arrows.add(q3)
        self.q_tags = VGroup(q1_tag, q2_tag, q3_tag)
        self.play(FadeOut(notes))

    # 5. R.
    def assemble(self) -> None:
        """Storyboard 5: the shadow lengths are R."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        r = BracketMatrix(n["r"], color=yellow, font_size=20, row_height=0.6)
        q = BracketMatrix(n["q"], color=t.text_color, font_size=20, row_height=0.6)
        card = VGroup(
            VGroup(self.mono("Q =", 22), q).arrange(RIGHT, buff=0.2),
            VGroup(self.mono("R =", 22), r).arrange(RIGHT, buff=0.2),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        card.move_to(RIGHT * 3.3 + UP * 0.45)
        self.play(FadeOut(self.a_card), FadeIn(card[0]))
        self.say("Q holds the three directions as columns.")
        self.play(FadeIn(card[1]))
        self.say("R holds the lengths: on the diagonal what was new, above it the shadows.")
        self.mark_poster()
        self.say("Below the diagonal, zeros: a1 uses only q1, a2 only q1 and q2.")
        checks = self.mono(
            f"Q.T @ Q = I: {n['orthonormal']}    Q @ R = A: {n['rebuilds']}", 20, yellow
        ).next_to(card, DOWN, buff=0.3)
        self.play(FadeIn(checks))
        self.say("Both checks pass: Q is orthonormal, and Q times R gives back A.")
        self.clear()

    # 6. Householder.
    def householder(self) -> None:
        """Storyboard 6: a mirror sends a1 onto the first axis."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        a1 = n["a"][:, 0].tolist()
        image = n["reflected"]
        normal = np.array(n["mirror_normal"])
        normal = normal / np.linalg.norm(normal)
        side1 = np.array([0.0, 1.0, 0.0])
        side2 = np.cross(normal, side1)
        corners = [
            1.1 * (s1 * side1 + s2 * side2) for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
        mirror = Polygon(*(at(c) for c in corners), color=t.muted_text_color, stroke_width=2)
        mirror.set_fill(t.muted_text_color, opacity=0.18)

        stage = self.stage()
        arrow = self.arrow((0, 0, 0), a1, blue)
        a_tag = self.tag("a1", a1, blue, RIGHT)
        path = DashedLine(at(a1), at(image), color=yellow, stroke_width=3)
        reflected = self.arrow((0, 0, 0), image, yellow)
        r_tag = self.tag(f"({', '.join(fmt(v + 0.0) for v in image)})", image, yellow, UP)
        # This beat has no matrices on the left, so move the 3-D view right.
        VGroup(mirror, stage, arrow, a_tag, path, reflected, r_tag).shift(RIGHT * 1.6)
        mirror.set_z_index(-1)
        self.play(FadeIn(stage), Create(arrow), FadeIn(a_tag))
        self.say("What PyTorch actually runs: Householder reflections.")
        self.play(FadeIn(mirror))
        self.say("A mirror is placed so that a1's reflection lands on the x axis.")
        self.play(Create(path))
        self.play(Transform(arrow, reflected), FadeOut(a_tag), FadeIn(r_tag))
        self.say(f"a1 becomes ({fmt(image[0])}, 0, 0): its full length on one axis, the rest zero.")
        self.say(
            "A second mirror does the same for the next column, below the first row. That builds R."
        )

        signs = n["signs"]
        q_card = (
            VGroup(
                self.mono("torch.linalg.qr(A):", 20),
                VGroup(
                    self.mono("R =", 22), BracketMatrix(n["torch_r"], color=yellow, font_size=22)
                ).arrange(RIGHT, buff=0.2),
                self.mono(f"diag signs {tuple(int(s) for s in signs)}", 20, yellow),
                self.mono(f"same as Gram-Schmidt up to signs: {n['same_up_to_signs']}", 20),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.25)
            .move_to(RIGHT * 3.6 + UP * 0.3)
        )
        self.play(FadeIn(q_card))
        self.say(
            "The mirror picks -|a1| rather than +|a1|, to avoid subtracting nearly equal numbers."
        )
        self.say("So PyTorch's R can have negative diagonal entries.")
        self.say("Q and R are unique only up to the signs of the columns.")
        self.clear()

    # Misconception: stability.
    def stability(self) -> None:
        """Gram-Schmidt against Householder on the Hilbert matrix."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"H = 10 x 10 Hilbert matrix,  condition number {fmt(n['cond'])}",
            "largest entry of |Q.T @ Q - I|:",
            f"  classical Gram-Schmidt   {fmt(n['loss_gs'])}",
            f"  torch.linalg.qr          {fmt(n['loss_hh'])}",
            colors={2: t.error_color, 3: t.highlight_color},
            font_size=24,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("A common belief: PyTorch computes QR with Gram-Schmidt, the way we just did.")
        self.play(FadeIn(rows[2:]))
        self.say(
            f"On a badly conditioned matrix, Gram-Schmidt's Q.T @ Q is off by {fmt(n['loss_gs'])}."
        )
        self.say("Its columns are not at right angles at all.")
        self.say("Householder's mirrors stay orthogonal to the last digit.")
        self.say("That is why PyTorch uses them.")
        self.clear()

    def code_beat(self) -> None:
        """The code, the modes, and where QR is used."""
        n, t = self.n, self.theme
        modes = n["modes"]
        rows = CodeLines(
            "Q, R = torch.linalg.qr(A)                # A is 5 x 3",
            f'mode="reduced"   Q {modes["reduced"][0]}  R {modes["reduced"][1]}',
            f'mode="complete"  Q {modes["complete"][0]}  R {modes["complete"][1]}',
            f'mode="r"         R only {modes["r"][1]}',
            f"householder_product(*torch.geqrf(A)) == Q:  {n['rebuilt_q']}",
            "torch.nn.init.orthogonal_(W)             # QR of a random matrix",
            f"W.T @ W == I: {n['orthogonal_init']}",
            colors={6: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:4]))
        self.say(
            "Reduced mode keeps only the directions A needs. Complete adds the rest of the space."
        )
        self.play(FadeIn(rows[4]))
        self.say(
            "geqrf returns the mirrors in compact form; householder_product rebuilds Q from them."
        )
        self.play(FadeIn(rows[5:]))
        self.say("orthogonal_ initialises a layer with a QR of a random matrix, so W.T @ W is I.")
        self.say("QR also solves least squares, and keeps directions apart in methods like Muon.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("A = QR: Q has orthonormal columns, R is upper-triangular", 26),
            self.words("Gram-Schmidt: subtract the shadows, normalise what is left", 26),
            self.words("R holds the lengths: new parts on the diagonal, shadows above", 26),
            self.words("PyTorch uses Householder mirrors, which stay orthogonal", 26),
            self.words(
                "Q and R are unique only up to the signs of the columns",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Right angles from any columns, with a record of how.")
        self.wait(1)
