"""D.05 The Hessian and curvature.

Goal: the Hessian H holds the second derivatives ∂²f/∂xᵢ∂xⱼ. It is
symmetric, and its eigenvectors are the directions in which the surface
bends most and least, with the eigenvalues as the amount of bending. At a
point where ∇f = 0, all positive eigenvalues mean a minimum, all negative a
maximum, mixed signs a saddle. With ∇f, H gives the quadratic model
f(x + δ) ≈ f(x) + ∇f·δ + ½ δᵀHδ, which hugs f near x and drifts away
farther out.

Misunderstanding it corrects: that ∇f = 0 means a minimum. At the centre of
a saddle the gradient is 0 too; only H tells them apart. And when an
eigenvalue is 0 the test says nothing: x² + y⁴ and x² + y³ have the same H
at 0, but only the first has a minimum there.

Steps: a bowl, a dome and a saddle with their Hessians, eigenvalues and
verdicts; the twisted saddle 2xy, whose H is not diagonal, and the curves
along its eigenvectors bending up and down; H symmetric, and hessian =
jacfwd(jacrev(f)); the quadratic model of cos x · cos y against the true
slice, and its error growing about 10³ times when the distance grows 10
times; a zero eigenvalue; a narrow valley with eigenvalues 1 and 25, where
gradient descent crawls; the n² size of a full Hessian.

Design choices: the surfaces are drawn in the same fixed oblique view as
D.02, with height scaled by SQUASH. Curvature along a direction is read from
the flat slice drawn beside the surface, not from the 3-D view.

Sources: PyTorch docs for ``torch.func.hessian``, ``torch.func.jacfwd``,
``torch.func.jacrev``, ``torch.func.grad`` and ``torch.linalg.eigh``.
Encyclopedia entry D.05.

Render it with:

    manim -qm gallery/d05_hessian.py HessianFilm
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
    Axes,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Text,
    VGroup,
    VMobject,
    Write,
)
from torch.func import grad, hessian, jacfwd, jacrev

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

SQUASH = 0.3
AZIM, ELEV = math.radians(-35), math.radians(35)
POINT = (0.4, 0.2)  # where the quadratic model is built
RADII = (0.1, 1.0)
VALLEY = (1.0, 25.0)  # eigenvalues of the narrow valley
START = (2.0, 0.5)
LR, STEPS = 0.07, 30
PARAMS = 1_000_000


def bowl(p: torch.Tensor) -> torch.Tensor:
    """x² + 2y²."""
    return p[..., 0] ** 2 + 2 * p[..., 1] ** 2


def dome(p: torch.Tensor) -> torch.Tensor:
    """-x² - 2y²."""
    return -bowl(p)


def saddle(p: torch.Tensor) -> torch.Tensor:
    """x² - y²."""
    return p[..., 0] ** 2 - p[..., 1] ** 2


def twist(p: torch.Tensor) -> torch.Tensor:
    """2xy: a saddle turned by 45°."""
    return 2 * p[..., 0] * p[..., 1]


def wave(p: torch.Tensor) -> torch.Tensor:
    """Cos x · cos y."""
    return torch.cos(p[..., 0]) * torch.cos(p[..., 1])


def valley(p: torch.Tensor) -> torch.Tensor:
    """A narrow valley, 0.5 (x² + 25 y²)."""
    return 0.5 * (VALLEY[0] * p[..., 0] ** 2 + VALLEY[1] * p[..., 1] ** 2)


SURFACES = (("bowl", bowl), ("dome", dome), ("saddle", saddle))


def verdict(eigenvalues: torch.Tensor) -> str:
    """What the eigenvalue signs say about a point where ∇f = 0."""
    if bool((eigenvalues > 0).all()):
        return "minimum"
    if bool((eigenvalues < 0).all()):
        return "maximum"
    if bool((eigenvalues == 0).any()):
        return "can't tell"
    return "saddle"


def mat(t: torch.Tensor) -> str:
    """A matrix as nested lists, each number by fmt."""
    return (
        "["
        + ", ".join("[" + ", ".join(fmt(v + 0.0) for v in row) + "]" for row in t.tolist())
        + "]"
    )


def vec(t: Any) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in torch.as_tensor(t).tolist()) + ")"


def d05_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    zero = torch.zeros(2)
    gallery = {}
    for name, fn in SURFACES:
        h = hessian(fn)(zero)
        e = torch.linalg.eigvalsh(h)
        gallery[name] = {"h": h, "eig": e, "grad": grad(fn)(zero), "verdict": verdict(e)}

    ht = hessian(twist)(zero)
    et, vt = torch.linalg.eigh(ht)

    p = torch.tensor(POINT)
    hw, gw, fw = hessian(wave)(p), grad(wave)(p), wave(p)

    def model(d: torch.Tensor) -> torch.Tensor:
        return fw + d @ gw + 0.5 * ((d @ hw) * d).sum(-1)

    angles = torch.linspace(0, 2 * math.pi, 73)
    circle = torch.stack([angles.cos(), angles.sin()], 1)
    errors = {r: (wave(p + r * circle) - model(r * circle)).abs().max().item() for r in RADII}

    flat_h = {
        name: hessian(fn)(zero)
        for name, fn in (
            ("y4", lambda q: q[0] ** 2 + q[1] ** 4),
            ("y3", lambda q: q[0] ** 2 + q[1] ** 3),
        )
    }

    hv = hessian(valley)(zero)
    ev = torch.linalg.eigvalsh(hv)
    path = [torch.tensor(START)]
    for _ in range(STEPS):
        path.append(path[-1] - LR * grad(valley)(path[-1]))
    walk = torch.stack(path)
    return {
        "gallery": gallery,
        "twist_h": ht,
        "twist_eig": et,
        "twist_vec": vt,
        "twist_grad": grad(twist)(zero),
        "wave_h": hw,
        "wave_grad": gw,
        "wave_value": fw.item(),
        "symmetric": bool(torch.allclose(hw, hw.T)),
        "fwd_rev": bool(torch.allclose(hw, jacfwd(jacrev(wave))(p))),
        "errors": errors,
        "flat_h": flat_h,
        "flat_eig": torch.linalg.eigvalsh(flat_h["y4"]).flip(0),
        "flat_verdict": verdict(torch.linalg.eigvalsh(flat_h["y4"])),
        "valley_eig": ev,
        "valley_ratio": (ev[-1] / ev[0]).item(),
        "walk": walk,
        "walk_values": valley(walk),
        "size_bytes": (torch.tensor(float(PARAMS), dtype=torch.float64) ** 2 * 4).item(),
    }


class HessianFilm(Film):
    """The D.05 film: second derivatives as the shape of a surface."""

    film_id = "d05_hessian"
    title = "D.05  The Hessian and curvature"

    def construct(self) -> None:
        """Play the film."""
        self.n = d05_numbers()
        self.theme = get_theme()
        self.promise()
        self.gallery()
        self.principal_axes()
        self.quadratic_model()
        self.flat_direction()
        self.narrow_valley()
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
            self.words("The gradient says which way is down.", 30),
            self.words("The Hessian says how the surface bends.", 28, self.theme.highlight_color),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Three surfaces, their second derivatives, and what those numbers predict.")
        self.play(FadeOut(lines))

    # Drawing a surface.
    def project(self, x: float, y: float, z: float, center: np.ndarray, scale: float) -> np.ndarray:
        """A point of a surface over [-1, 1]² on screen, in the oblique view."""
        dz = z * SQUASH
        sx = x * math.cos(AZIM) - y * math.sin(AZIM)
        depth = x * math.sin(AZIM) + y * math.cos(AZIM)
        sy = dz * math.cos(ELEV) + depth * math.sin(ELEV)
        return center + scale * np.array([sx, sy, 0.0])

    def mesh(self, fn: Any, center: np.ndarray, scale: float, color: str) -> VGroup:
        """A wireframe of fn over [-1, 1]²."""
        lines = VGroup()
        s = torch.linspace(-1, 1, 30)
        for c in torch.linspace(-1, 1, 9).tolist():
            for along_x in (True, False):
                pts = torch.stack([s, c + 0 * s], 1) if along_x else torch.stack([c + 0 * s, s], 1)
                z = fn(pts)
                screen = [
                    self.project(a, b, h, center, scale)
                    for (a, b), h in zip(pts.tolist(), z.tolist(), strict=True)
                ]
                lines.add(
                    VMobject(
                        stroke_color=color, stroke_width=1.6, stroke_opacity=0.7
                    ).set_points_as_corners(screen)
                )
        return lines

    def gallery(self) -> None:
        """Storyboard 1 and 2: bowl, dome and saddle with their Hessians."""
        n, t = self.n, self.theme
        centers = [np.array([x, 0.9, 0.0]) for x in (-4.4, 0.0, 4.4)]
        panels = VGroup()
        notes = VGroup()
        formulas = ("x² + 2y²", "-x² - 2y²", "x² - y²")
        colors = {"minimum": t.int_color, "maximum": t.error_color, "saddle": t.highlight_color}
        for (name, fn), center, formula in zip(SURFACES, centers, formulas, strict=True):
            g = n["gallery"][name]
            panels.add(self.mesh(fn, center, 1.3, t.forward_color))
            note = VGroup(
                self.words(f"f = {formula}", 22, t.forward_color),
                self.code(f"H = {mat(g['h'])}", 18),
                self.code(f"eigenvalues {vec(g['eig'])}", 18),
                self.words(g["verdict"], 24, colors[g["verdict"]]),
            ).arrange(DOWN, buff=0.15)
            notes.add(note.move_to(center + DOWN * 2.75))
        self.play(Create(panels[0]), FadeIn(notes[0][0]), run_time=2)
        self.say("A bowl. At its centre ∇f = 0: the ground is level.")
        self.play(FadeIn(notes[0][1:3]))
        self.say(
            "H holds the second derivatives. Both eigenvalues are positive: it curves up every way."
        )
        self.play(FadeIn(notes[0][3]))
        self.say("So the centre is a minimum.")
        self.play(Create(panels[1]), FadeIn(notes[1]), run_time=2)
        self.say("Flip it into a dome. Both eigenvalues are negative: a maximum.")
        self.play(Create(panels[2]), FadeIn(notes[2]), run_time=2)
        g = n["gallery"]["saddle"]
        self.say(
            f"A saddle. ∇f = {vec(g['grad'])} here too, "
            "but one eigenvalue is positive and one negative."
        )
        self.mark_poster()
        self.say("Up one way, down the other. ∇f = 0 alone doesn't tell you it's a minimum.")
        self.clear()

    # 3. Eigenvectors.
    def principal_axes(self) -> None:
        """Storyboard 3: the twisted saddle and its eigenvectors."""
        n, t = self.n, self.theme
        center, scale = np.array([-3.6, -0.1, 0.0]), 1.8
        surface = self.mesh(twist, center, scale, t.forward_color)
        e, v = n["twist_eig"], n["twist_vec"]
        colors = (t.j_hat_color, t.i_hat_color)  # down, up
        curves = VGroup()
        s = torch.linspace(-1, 1, 40)
        for k in range(2):
            d = v[:, k]
            pts = s[:, None] * d[None, :] / d.abs().max()
            z = twist(pts)
            screen = [
                self.project(a, b, h, center, scale)
                for (a, b), h in zip(pts.tolist(), z.tolist(), strict=True)
            ]
            curves.add(
                VMobject(stroke_color=colors[k], stroke_width=6).set_points_as_corners(screen)
            )
        notes = VGroup(
            self.words("f = 2xy", 24, t.forward_color),
            self.code(f"H = {mat(n['twist_h'])}", 22),
            self.code(f"eigenvalue {fmt(e[1])}, along {vec(v[:, 1])}", 19, colors[1]),
            self.code(f"eigenvalue {fmt(e[0])}, along {vec(v[:, 0])}", 19, colors[0]),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        notes.move_to(UP * 1.2).align_to(RIGHT * 0.2, LEFT)
        self.play(Create(surface), FadeIn(notes[:2]), run_time=2)
        self.say("Now a saddle turned by 45°: f = 2xy. Its H is not diagonal.")
        self.say("Along x or along y, f doesn't bend at all. The bending is on the diagonals.")
        self.play(Create(curves[1]), FadeIn(notes[2]))
        self.say("The eigenvectors of H find them.")
        self.say(f"Along {vec(v[:, 1])} the surface bends up, with curvature {fmt(e[1])}.")
        self.play(Create(curves[0]), FadeIn(notes[3]))
        self.say(
            f"Along {vec(v[:, 0])} it bends down, with {fmt(e[0])}. These are the principal axes."
        )
        code = (
            self.block(
                f"torch.allclose(H, H.T)  # {n['symmetric']}",
                f"hessian(f) == jacfwd(jacrev(f))  # {n['fwd_rev']}",
                size=20,
            )
            .next_to(notes, DOWN, buff=0.5)
            .align_to(notes, LEFT)
        )
        self.play(FadeIn(code))
        self.say("H is symmetric: ∂²f/∂x∂y = ∂²f/∂y∂x. torch.func.hessian is jacfwd of jacrev.")
        self.clear()

    # 4. The quadratic model.
    def quadratic_model(self) -> None:
        """Storyboard 4: the model hugs f near the point and drifts away farther out."""
        n, t = self.n, self.theme
        gx, hxx, f0 = n["wave_grad"][0].item(), n["wave_h"][0, 0].item(), n["wave_value"]
        axes = Axes(
            x_range=(-2.5, 2.5, 0.5),
            y_range=(-1.5, 1.5, 0.5),
            x_length=7.0,
            y_length=4.2,
            axis_config={"color": t.stroke_color, "include_tip": False},
        ).move_to(LEFT * 2.8 + DOWN * 0.4)
        ticks = VGroup(
            *(
                self.code(fmt(v), 16).next_to(axes.c2p(v, 0), DOWN, buff=0.1)
                for v in (-2, -1, 1, 2)
            ),
            *(self.code(fmt(v), 16).next_to(axes.c2p(0, v), LEFT, buff=0.1) for v in (-1, 1)),
        )
        s = torch.linspace(-2.5, 2.5, 120)
        p = torch.tensor(POINT)
        true = wave(p + torch.stack([s, 0 * s], 1))
        model = f0 + gx * s + 0.5 * hxx * s**2
        keep = model > -1.5
        true_curve = VMobject(stroke_color=t.forward_color, stroke_width=4).set_points_as_corners(
            [axes.c2p(a, b) for a, b in zip(s.tolist(), true.tolist(), strict=True)]
        )
        model_curve = VMobject(
            stroke_color=t.highlight_color, stroke_width=4
        ).set_points_as_corners(
            [axes.c2p(a, b) for a, b in zip(s[keep].tolist(), model[keep].tolist(), strict=True)]
        )
        dot = Dot(axes.c2p(0, f0), color=t.text_color)
        legend = VGroup(
            self.words("f = cos x · cos y, along x", 22, t.forward_color),
            self.words("f + ∇f·δ + ½ δᵀHδ", 22, t.highlight_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        legend.move_to(UP * 2.2).align_to(RIGHT * 1.6, LEFT)
        self.play(Create(axes), FadeIn(ticks), Create(true_curve), FadeIn(dot), FadeIn(legend[0]))
        self.say(f"A curved function, cos x · cos y, sliced along x through {vec(POINT)}.")
        self.play(Create(model_curve), FadeIn(legend[1]))
        self.say(
            "The gradient and H build a quadratic model at the point. "
            "Near it, the two curves touch."
        )
        e1, e2 = (n["errors"][r] for r in RADII)
        table = (
            self.block(
                f"error within {fmt(RADII[0])}: {fmt(e1)}",
                f"error within {fmt(RADII[1])}: {fmt(e2)}",
                f"ratio: {fmt(round(e2 / e1))}",
                size=20,
            )
            .next_to(legend, DOWN, buff=0.5)
            .align_to(legend, LEFT)
        )
        self.play(FadeIn(table))
        self.say("Farther out they drift apart. The model is good near x, and only near x.")
        self.say(
            f"Ten times farther, the error grows about {fmt(round(e2 / e1))} times: "
            "it shrinks like distance cubed."
        )
        self.clear()

    def flat_direction(self) -> None:
        """A zero eigenvalue: the test can't tell."""
        n, t = self.n, self.theme
        h4, h3 = n["flat_h"]["y4"], n["flat_h"]["y3"]
        rows = self.block(
            f"hessian(x² + y⁴) at 0  # {mat(h4)}",
            f"hessian(x² + y³) at 0  # {mat(h3)}",
            f"eigenvalues {' and '.join(fmt(v + 0.0) for v in n['flat_eig'].tolist())}"
            f"  →  {n['flat_verdict']}",
            size=22,
        ).move_to(UP * 0.6)
        rows[2].set_color(t.error_color)
        self.play(FadeIn(rows[:2]))
        self.say("One warning. These two functions have exactly the same Hessian at 0.")
        self.play(FadeIn(rows[2]))
        self.say("x² + y⁴ has a minimum there; x² + y³ doesn't, since y³ goes negative.")
        self.say(
            "With a zero eigenvalue the second derivatives can't decide. The test is inconclusive."
        )
        self.play(FadeOut(rows))

    # 5. A narrow valley.
    def narrow_valley(self) -> None:
        """Storyboard 5: eigenvalues 1 and 25; descent crawls."""
        n, t = self.n, self.theme
        axes = Axes(
            x_range=(-2.5, 2.5, 0.5),
            y_range=(-1, 1, 0.5),
            x_length=7.2,
            y_length=3.6,
            axis_config={"color": t.stroke_color, "include_tip": False, "stroke_opacity": 0.5},
        ).move_to(LEFT * 2.6 + DOWN * 0.3)
        rings = VGroup()
        angles = torch.linspace(0, 2 * math.pi, 120)
        for c in (0.1, 0.5, 1.2, 2.0, 3.0):
            a, b = math.sqrt(2 * c / VALLEY[0]), math.sqrt(2 * c / VALLEY[1])
            pts = torch.stack([a * angles.cos(), b * angles.sin()], 1)
            rings.add(
                VMobject(stroke_color=t.forward_color, stroke_width=2).set_points_as_corners(
                    [axes.c2p(x, y) for x, y in pts.tolist()]
                )
            )
        walk = n["walk"].tolist()
        steps = VGroup(
            *(
                Line(axes.c2p(*a), axes.c2p(*b), color=t.highlight_color, stroke_width=3)
                for a, b in pairwise(walk)
            )
        )
        e = n["valley_eig"].tolist()
        values = n["walk_values"].tolist()
        notes = VGroup(
            self.code(f"eigenvalues {fmt(e[0])} and {fmt(e[1])}", 20),
            self.code(f"ratio {fmt(n['valley_ratio'])}", 20, t.error_color),
            self.code(f"after {STEPS} steps, x = {fmt(walk[-1][0])}", 20, t.highlight_color),
            self.code(f"f: {fmt(values[0])} → {fmt(values[-1])}", 20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        notes.move_to(UP * 1.6).align_to(RIGHT * 1.9, LEFT)
        self.play(Create(axes), Create(rings), FadeIn(notes[:2]))
        self.say(
            f"Last, a narrow valley. Its curvatures are {fmt(e[0])} along x "
            f"and {fmt(e[1])} along y."
        )
        self.say(
            f"That ratio, {fmt(n['valley_ratio'])}, is the condition number. "
            "It decides how fast descent can go."
        )
        self.play(Create(steps, lag_ratio=1), run_time=4)
        self.play(FadeIn(notes[2:]))
        self.say(
            "A step small enough not to overshoot across y is tiny along x. "
            "The walk bounces and crawls."
        )
        self.say(
            f"After {STEPS} steps it is still at x = {fmt(walk[-1][0])}. "
            "Gradient descent, O.02, picks this up."
        )
        size = (
            self.code(f"H for {PARAMS:,} params: {fmt(n['size_bytes'] / 1e12)} TB", 20)
            .next_to(notes, DOWN, buff=0.45)
            .align_to(notes, LEFT)
        )
        self.play(FadeIn(size))
        self.say(
            "And H has n² entries: for a million parameters, "
            f"{fmt(n['size_bytes'] / 1e12)} TB in float32."
        )
        self.say("So large models use Hessian-vector products instead, D.13.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("H holds the second derivatives; it is symmetric", 26),
            self.words("its eigenvectors are the directions of most and least bending", 26),
            self.words("at ∇f = 0: all > 0 minimum, all < 0 maximum, mixed saddle", 26),
            self.words("a big eigenvalue ratio makes gradient descent crawl", 26),
            self.words("∇f = 0 is not enough: a saddle has it too", 26, self.theme.highlight_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Second-order optimizers and learning-rate limits both read these curvatures.")
        self.wait(1)
