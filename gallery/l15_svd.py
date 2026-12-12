"""L.15 Singular value decomposition and rank.

Goal: every matrix is a rotation, then a stretch along the axes, then
another rotation: A = U Σ Vᵀ. The stretches s1 >= s2 >= ... are the singular
values. Written as a sum, A = s1 u1 v1ᵀ + s2 u2 v2ᵀ + ..., and keeping only the
first k layers gives the best rank-k copy of A: its error, in the spectral
norm, is exactly the first value left out, s(k+1).

Misunderstanding it corrects: that the rank of a matrix is the number of
singular values that are not zero. In floating point they are almost never
exactly zero. torch.linalg.matrix_rank counts the values above a tolerance,
s1 · max(m, n) · eps by default, so rank is a question with a threshold.

Steps: the unit circle and the right-singular vectors of a 2 x 2 matrix;
Vᵀ turns them onto the axes; Σ stretches the circle into an ellipse; U turns
it into place, matching A applied directly; A as two rank-1 layers; a
96 x 96 picture as a matrix, its singular values on a log scale, and its
first rank-1 layers; rebuilds from k = 1, 2, 5, 10 and 23 layers, with the
spectral error equal to s(k+1) each time; matrix_rank's threshold on the bar
chart; a noisy low-rank matrix whose rank depends on atol; the NaN gradient
of U for repeated singular values, and svdvals, which is safe; svd_lowrank
and low-rank layers.

Design choices: v1 is yellow and v2 blue, and they keep their colours
through every step, so you can follow them. The picture is made by PyTorch
from a few shapes, so it needs no file. Kept layers are yellow on the bar
chart and the first value left out is marked, because it is the error.

Limits: the 2 x 2 example has a positive determinant, so U and V can both be
rotations. With a negative determinant, one of them must include a mirror.

Sources: PyTorch docs for ``torch.linalg.svd``, ``torch.linalg.svdvals``,
``torch.linalg.matrix_rank``, ``torch.linalg.matrix_norm`` and
``torch.svd_lowrank``; Eckart and Young (1936); Trefethen and Bau, Numerical
Linear Algebra, lectures 4 and 5. Encyclopedia entry L.15.

Render it with:

    manim -qm gallery/l15_svd.py SVDFilm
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
    ApplyMatrix,
    Arrow,
    Circle,
    Create,
    DashedLine,
    FadeIn,
    FadeOut,
    ImageMobject,
    Line,
    NumberPlane,
    Rectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

MAP = [[2.0, 1.5], [0.5, 1.0]]
SIZE = 96
RANKS = [1, 2, 5, 10, 23]
BARS = 30
SEED = 0


def picture(n: int = SIZE) -> torch.Tensor:
    """A small grey picture made of a few shapes: sky, sun, hills, towers."""
    y, x = torch.meshgrid(
        torch.linspace(0, 1, n, dtype=torch.float64),
        torch.linspace(0, 1, n, dtype=torch.float64),
        indexing="ij",
    )
    img = 0.85 - 0.5 * y
    img = torch.where((x - 0.7) ** 2 + (y - 0.3) ** 2 < 0.12**2, torch.ones_like(img), img)
    img = torch.where(y > 0.62 + 0.08 * torch.sin(6 * x), 0.25 + 0.1 * y, img)
    for x0, x1, top in ((0.08, 0.2, 0.35), (0.24, 0.3, 0.5), (0.34, 0.46, 0.42)):
        img = torch.where((x > x0) & (x < x1) & (y > top), torch.full_like(img, 0.08), img)
    return img


def rotations(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """U, S, V of a 2 x 2 matrix with det > 0, signs chosen so U and V are rotations."""
    u, s, vh = torch.linalg.svd(a)
    v = vh.T.clone()
    u = u.clone()
    if torch.det(v) < 0:  # flipping u1 and v1 together leaves s1 u1 v1ᵀ unchanged
        v[:, 0] *= -1
        u[:, 0] *= -1
    return u, s, v


def angle(m: torch.Tensor) -> float:
    """The angle, in degrees, of the rotation m."""
    return math.degrees(math.atan2(m[1, 0].item(), m[0, 0].item()))


def l15_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(MAP, dtype=torch.float64)
    u, s, v = rotations(a)

    img = picture()
    pu, ps, pvh = torch.linalg.svd(img)
    eps = torch.finfo(img.dtype).eps
    rebuilds = {}
    for k in RANKS:
        approx = pu[:, :k] @ torch.diag(ps[:k]) @ pvh[:k]
        rebuilds[k] = {
            "image": approx,
            "relative": (
                torch.linalg.matrix_norm(img - approx) / torch.linalg.matrix_norm(img)
            ).item(),
            "spectral": torch.linalg.matrix_norm(img - approx, ord=2).item(),
            "next": ps[k].item(),
            "stored": k * (2 * SIZE + 1),
        }
    layers = [ps[i] * torch.outer(pu[:, i], pvh[i]) for i in range(3)]

    g = torch.Generator().manual_seed(SEED)
    low = torch.randn(6, 2, generator=g) @ torch.randn(2, 4, generator=g)
    noisy = low + 1e-3 * torch.randn(6, 4, generator=g)

    x = torch.eye(3, dtype=torch.float64, requires_grad=True)
    uu, _, _ = torch.linalg.svd(x)
    uu.sum().backward()
    assert x.grad is not None
    nan_grad = bool(torch.isnan(x.grad).all())
    y = torch.eye(3, dtype=torch.float64, requires_grad=True)
    torch.linalg.svdvals(y).sum().backward()
    assert y.grad is not None

    # A weight that is nearly rank 8, like many trained layers.
    w = torch.randn(256, 8, generator=g) @ torch.randn(8, 128, generator=g)
    w = w + 0.01 * torch.randn(256, 128, generator=g)
    torch.manual_seed(SEED)
    _, approx_s, _ = torch.svd_lowrank(w, q=8, niter=4)
    exact_s = torch.linalg.svdvals(w)[:8]
    return {
        "a": a,
        "u": u,
        "s": s.tolist(),
        "v": v,
        "rebuilds_a": bool(torch.allclose(u @ torch.diag(s) @ v.T, a)),
        "v_angle": angle(v),
        "u_angle": angle(u),
        "picture": img,
        "sigma": ps.tolist(),
        "picture_rank": int(torch.linalg.matrix_rank(img)),
        "tolerance": (ps[0] * SIZE * eps).item(),
        "rebuilds": rebuilds,
        "layers": layers,
        "low_values": torch.linalg.svdvals(low).tolist(),
        "low_rank": int(torch.linalg.matrix_rank(low)),
        "noisy_values": torch.linalg.svdvals(noisy).tolist(),
        "noisy_rank": int(torch.linalg.matrix_rank(noisy)),
        "noisy_rank_atol": int(torch.linalg.matrix_rank(noisy, atol=1e-2)),
        "nan_grad": nan_grad,
        "svdvals_grad": y.grad.diag().tolist(),
        "lowrank_error": ((approx_s - exact_s).abs() / exact_s).max().item(),
    }


def to_image(m: torch.Tensor, height: float, centred: bool = False) -> ImageMobject:
    """A matrix as a grey picture. centred=True puts 0 at mid grey."""
    values = m.detach().double()
    if centred:
        top = values.abs().max().clamp_min(1e-12)
        values = 0.5 + 0.5 * values / top
    grey = (values.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    rgb = np.stack([grey, grey, grey], axis=-1)
    image = ImageMobject(rgb).set_resampling_algorithm(0)  # nearest: keep pixels sharp
    image.height = height
    return image


class SVDFilm(Film):
    """The L.15 film: rotate, stretch, rotate; then rank-k pictures."""

    film_id = "l15_svd"
    title = "L.15  Singular value decomposition and rank"

    def construct(self) -> None:
        """Play the film."""
        self.n = l15_numbers()
        self.theme = get_theme()
        self.promise()
        self.geometry()
        self.two_layers()
        self.picture_beat()
        self.rank_k()
        self.threshold()
        self.gradients()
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

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("Every matrix: turn, stretch, turn.", 32),
            self.words(
                "Keep the biggest stretches and you keep most of the matrix.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("The singular value decomposition, A = U Σ Vᵀ, shows what a matrix does.")
        self.say("First the geometry, then a picture rebuilt from a few layers.")
        self.play(FadeOut(lines))

    # 1 to 4. Geometry.
    def geometry(self) -> None:
        """Storyboard 1 to 4: the unit circle under Vᵀ, Σ and U."""
        n, t = self.n, self.theme
        yellow, blue = t.highlight_color, t.forward_color
        unit = 1.05
        center = np.array([-3.2, -0.2, 0.0])
        s1, s2 = n["s"]

        def world() -> tuple[NumberPlane, VGroup]:
            plane = NumberPlane(
                x_range=[-3, 3, 1],
                y_range=[-2.4, 2.4, 1],
                x_length=6 * unit,
                y_length=4.8 * unit,
                background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.25},
                axis_config={"stroke_color": t.stroke_color, "stroke_opacity": 0.6},
            ).move_to(center)
            circle = Circle(radius=unit, color=t.text_color, stroke_width=4).move_to(center)
            v = n["v"]
            arrows = VGroup(
                Arrow(
                    center,
                    center + unit * np.array([v[0, 0].item(), v[1, 0].item(), 0]),
                    buff=0,
                    color=yellow,
                    stroke_width=6,
                ),
                Arrow(
                    center,
                    center + unit * np.array([v[0, 1].item(), v[1, 1].item(), 0]),
                    buff=0,
                    color=blue,
                    stroke_width=6,
                ),
            )
            return plane, VGroup(circle, arrows)

        def apply(m: torch.Tensor) -> np.ndarray:
            return m.numpy()

        plane, shape = world()
        a_card = VGroup(self.mono("A =", 24), BracketMatrix(n["a"], font_size=24)).arrange(
            RIGHT, buff=0.2
        )
        a_card.move_to(RIGHT * 3.6 + UP * 1.7)
        self.play(Create(plane), FadeIn(a_card))
        self.play(Create(shape[0]))
        self.say("A 2 x 2 matrix, and the unit circle: every vector of length 1.")
        ghost = shape[0].copy().set_stroke(color=t.muted_text_color, width=3)
        self.add(ghost)
        self.play(ApplyMatrix(apply(n["a"]), ghost, about_point=center), run_time=2)
        self.say("A turns the circle into an ellipse. SVD explains how, in three simple moves.")
        self.play(ghost.animate.set_stroke(opacity=0.35))

        self.play(Create(shape[1]))
        v1 = n["v"][:, 0].tolist()
        first = f"({fmt(v1[0])}, {fmt(v1[1])})"
        self.say(f"Two special directions on the circle: v1 = {first}, and v2 at right angles.")
        self.say("They are the right-singular vectors: the columns of V.")

        steps = (
            VGroup(
                self.mono(f"1. Vᵀ  turns by {fmt(-n['v_angle'])}°", 22),
                self.mono(f"2. Σ   stretches by {fmt(s1)} and {fmt(s2)}", 22),
                self.mono(f"3. U   turns by {fmt(n['u_angle'])}°", 22),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.35)
            .move_to(RIGHT * 3.6 + DOWN * 0.2)
        )
        vt = n["v"].T
        self.play(FadeIn(steps[0]))
        self.play(ApplyMatrix(apply(vt), shape, about_point=center), run_time=2)
        self.say("Step 1, Vᵀ: a rotation that lays v1 on the x axis and v2 on the y axis.")
        self.say("A rotation keeps the circle a circle. Only the arrows show it has turned.")

        sigma = torch.diag(torch.tensor(n["s"], dtype=torch.float64))
        self.play(FadeIn(steps[1]))
        self.play(ApplyMatrix(apply(sigma), shape, about_point=center), run_time=2)
        self.say(f"Step 2, Σ: stretch along the axes. x by σ1 = {fmt(s1)}, y by σ2 = {fmt(s2)}.")
        self.say("The circle becomes an ellipse lying flat. σ1 and σ2 are the singular values.")

        self.play(FadeIn(steps[2]))
        self.play(ApplyMatrix(apply(n["u"]), shape, about_point=center), run_time=2)
        self.say(f"Step 3, U: one more rotation, by {fmt(n['u_angle'])}°.")
        self.play(ghost.animate.set_stroke(color=yellow, opacity=1, width=8), run_time=0.8)
        self.play(
            ghost.animate.set_stroke(color=t.muted_text_color, opacity=0.6, width=3), run_time=0.8
        )
        self.say(f"It lands exactly on the ellipse A made. U Σ Vᵀ equals A: {n['rebuilds_a']}.")
        self.mark_poster()
        self.say("v1 ends on the long axis, σ1 long. That is the direction A stretches most.")
        self.say("Every matrix works this way: turn, stretch along the axes, turn.")
        self.clear()

    def two_layers(self) -> None:
        """A as a sum of rank-1 layers."""
        n, t = self.n, self.theme
        s1, s2 = n["s"]
        rows = CodeLines(
            "A = σ1 · u1 v1ᵀ  +  σ2 · u2 v2ᵀ",
            f"  = {fmt(s1)} · u1 v1ᵀ  +  {fmt(s2)} · u2 v2ᵀ",
            "each u vᵀ is a rank-1 matrix: one column times one row",
            colors={1: t.highlight_color},
            font_size=26,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("The same factorization, read as a sum: one layer for each singular value.")
        self.play(FadeIn(rows[2]))
        self.say(f"The first layer carries {fmt(s1)}, the second only {fmt(s2)}.")
        self.say("Drop the small layers and you lose little. That is the idea behind compression.")
        self.clear()

    # 5. A picture.
    def bars(self, highlight: int | None = None, next_one: bool = False) -> VGroup:
        """The first BARS singular values of the picture, on a log scale."""
        t = self.theme
        sigma = self.n["sigma"][:BARS]
        low, high = -16.0, 2.0
        width, height = 5.6, 3.4
        left, bottom = 0.9, -1.9
        group = VGroup()
        for i, value in enumerate(sigma):
            level = (max(math.log10(value), low) - low) / (high - low)
            color = t.muted_text_color
            if highlight is not None and i < highlight:
                color = t.highlight_color
            if highlight is not None and next_one and i == highlight:
                color = t.error_color
            bar = Rectangle(
                width=width / BARS * 0.7, height=max(level * height, 0.02), stroke_width=0
            )
            bar.set_fill(color, opacity=1)
            bar.move_to([left + (i + 0.5) * width / BARS, bottom, 0], aligned_edge=DOWN)
            group.add(bar)
        axis = Line([left, bottom, 0], [left + width, bottom, 0], color=t.stroke_color)
        labels = VGroup()
        for power in (0, -8, -16):
            y = bottom + (power - low) / (high - low) * height
            labels.add(self.mono(f"1e{power}", 16, t.muted_text_color).move_to([left - 0.45, y, 0]))
        name = self.mono(f"singular values σ1 … σ{BARS} (log scale)", 18).next_to(
            axis, DOWN, buff=0.15
        )
        return VGroup(group, axis, labels, name)

    def picture_beat(self) -> None:
        """Storyboard 5: a picture as a matrix, and its singular values."""
        n = self.n
        self.image = to_image(n["picture"], 3.6).move_to(LEFT * 3.6 + UP * 0.2)
        caption = self.mono(f"{SIZE} x {SIZE} = {SIZE * SIZE:,} numbers", 20).next_to(
            self.image, DOWN, buff=0.2
        )
        self.play(FadeIn(self.image), FadeIn(caption))
        self.say("A grey picture is a matrix.")
        self.say(f"{SIZE} rows, {SIZE} columns, one brightness per pixel.")
        self.chart = self.bars()
        self.play(FadeIn(self.chart))
        sigma = n["sigma"]
        self.say("Its singular values fall fast.")
        self.say(f"σ1 = {fmt(sigma[0])}, σ2 = {fmt(sigma[1])}, σ10 = {fmt(sigma[9])}.")
        self.say(f"After σ{n['picture_rank']} they drop to about 1e-15.")
        self.say("That is rounding noise, not picture.")
        self.play(FadeOut(caption))

        layers = VGroup()
        tiles = []
        for k, layer in enumerate(n["layers"]):
            tile = to_image(layer, 1.5, centred=True)
            tiles.append(tile)
            label = self.mono(f"σ{k + 1} u{k + 1} v{k + 1}ᵀ", 18)
            layers.add(label)
        row = [
            tiles[0],
            self.mono("+", 26),
            tiles[1],
            self.mono("+", 26),
            tiles[2],
            self.mono("+ …", 26),
        ]
        x = -1.8
        for item in row:
            item.move_to([x + item.width / 2, -0.1, 0])
            x += item.width + 0.25
        for label, tile in zip(layers, tiles, strict=True):
            label.next_to(tile, DOWN, buff=0.15)
        self.play(
            FadeOut(self.chart), self.image.animate.scale(0.75).move_to(LEFT * 4.9 + UP * 0.2)
        )
        for k in range(3):
            self.play(
                FadeIn(tiles[k]), FadeIn(layers[k]), *([FadeIn(row[2 * k + 1])] if k < 3 else [])
            )
            if k == 0:
                self.say("The SVD writes the picture as a sum of layers.")
                self.say("Each layer is one column times one row.")
        self.say("In these tiles grey is zero, lighter is positive and darker is negative.")
        self.say("The first layer is a blurry average.")
        self.say("Each next one adds detail, weighted by its σ.")
        self.play(*(FadeOut(m) for m in [*tiles, *layers, *row[1::2]]))
        self.play(self.image.animate.scale(1 / 0.75).move_to(LEFT * 3.6 + UP * 0.2))

    # 6. Rank-k rebuilds.
    def rank_k(self) -> None:
        """Storyboard 6: keep k layers; the spectral error is the next singular value."""
        n, t = self.n, self.theme
        self.chart = self.bars()
        self.play(FadeIn(self.chart))
        readout = VGroup()
        shown = self.image
        for k in RANKS:
            info = n["rebuilds"][k]
            new_image = to_image(info["image"], 3.6).move_to(shown)
            new_chart = self.bars(highlight=k, next_one=True)
            new_readout = CodeLines(
                f"k = {k}:  {info['stored']:,} numbers stored",
                f"relative error  {fmt(info['relative'])}",
                f"‖A - A_k‖₂ = {fmt(info['spectral'])}   σ{k + 1} = {fmt(info['next'])}",
                colors={2: t.error_color},
                font_size=18,
            ).move_to(RIGHT * 3.6 + UP * 2.1)
            self.play(
                FadeOut(shown),
                FadeIn(new_image),
                FadeOut(self.chart),
                FadeIn(new_chart),
                FadeOut(readout),
                FadeIn(new_readout),
                run_time=1.2,
            )
            shown, self.chart, readout = new_image, new_chart, new_readout
            if k == 1:
                self.say("Keep one layer.")
                self.say("You see the overall shading, and the towers as stripes.")
                self.say(f"The error, in the spectral norm, is {fmt(info['spectral'])}.")
                self.say("That is exactly σ2, the first value we dropped.")
            elif k == 2:
                self.say(f"Two layers: {info['stored']:,} numbers instead of {SIZE * SIZE:,}.")
                self.say("The error is now σ3.")
            elif k == 5:
                self.say("Five layers: the sun appears, and the error is σ6.")
                self.say("It is always the next σ.")
                self.say("This is the Eckart-Young theorem: no rank-k matrix gets closer to A.")
            elif k == 10:
                self.say(f"Ten layers: {fmt(100 * info['relative'])} percent error.")
                self.say("And it uses a fifth of the numbers.")
            else:
                self.say(f"With {k} layers the picture is exact, to rounding.")
                self.say(f"The error and σ{k + 1} are both rounding noise now, near 1e-14.")
        self.image = shown
        self.readout = readout

    # 7. Rank and its threshold.
    def threshold(self) -> None:
        """Storyboard 7 and the misconception: rank is a threshold."""
        n, t = self.n, self.theme
        self.play(FadeOut(self.readout))
        low, high, height, bottom = -16.0, 2.0, 3.4, -1.9
        y = bottom + (math.log10(n["tolerance"]) - low) / (high - low) * height
        line = DashedLine([0.9, y, 0], [6.5, y, 0], color=t.highlight_color, stroke_width=3)
        label = self.mono(
            f"dashed line: σ1·{SIZE}·ε = {fmt(n['tolerance'])}", 18, t.highlight_color
        )
        label.move_to(RIGHT * 3.6 + UP * 1.6)
        result = self.mono(f"torch.linalg.matrix_rank(A)  # {n['picture_rank']}", 20)
        result.move_to(RIGHT * 3.6 + UP * 2.1)
        self.play(Create(line), FadeIn(label))
        self.say("A common belief: the rank is the number of singular values that are not zero.")
        self.say("Here none are exactly zero. The smallest are about 1e-15, from rounding.")
        self.play(FadeIn(result))
        self.say("matrix_rank counts the values above σ1 · max(m, n) · ε.")
        self.say(f"Here that gives {n['picture_rank']}.")
        self.clear()

        noisy = n["noisy_values"]
        rows = CodeLines(
            "B = 6 x 2 @ 2 x 4                  # rank 2 by construction",
            f"svdvals(B)  {', '.join(fmt(v) for v in n['low_values'])}",
            f"matrix_rank(B)               # {n['low_rank']}",
            "B + 0.001 · noise",
            f"svdvals     {', '.join(fmt(v) for v in noisy)}",
            f"matrix_rank(B + noise)               # {n['noisy_rank']}",
            f"matrix_rank(B + noise, atol=1e-2)    # {n['noisy_rank_atol']}",
            colors={5: t.error_color, 6: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("A 6 x 4 matrix built with rank 2.")
        self.say(f"Two values are tiny, and matrix_rank says {n['low_rank']}.")
        self.play(FadeIn(rows[3:6]))
        self.say("Add noise of size 0.001 and the tiny values grow past the tolerance.")
        self.say(f"Now matrix_rank says {n['noisy_rank']}.")
        self.play(FadeIn(rows[6]))
        self.say("Tell matrix_rank what counts as noise, with atol, and it says 2 again.")
        self.say("So rank is not a fact about the numbers alone. It needs a threshold.")
        self.clear()

    def gradients(self) -> None:
        """Edge case: the gradient of U at repeated singular values."""
        n, t = self.n, self.theme
        grads = ", ".join(fmt(v) for v in n["svdvals_grad"])
        rows = CodeLines(
            "X = torch.eye(3, requires_grad=True)     # σ = 1, 1, 1",
            "U, S, Vh = torch.linalg.svd(X);  U.sum().backward()",
            f"X.grad is NaN everywhere: {n['nan_grad']}",
            "torch.linalg.svdvals(X).sum().backward()",
            f"X.grad diagonal  ({grads})",
            colors={2: t.error_color, 4: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("One edge case. When singular values are equal, U and V are not unique.")
        self.say("Any rotation inside that equal block works.")
        self.say("So the gradient through U has no answer: NaN.")
        self.play(FadeIn(rows[3:]))
        self.say("If your loss only needs the singular values, use svdvals.")
        self.say("Its gradient is well defined.")
        self.clear()

    def code_beat(self) -> None:
        """The code, and where low rank is used."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "U, S, Vh = torch.linalg.svd(A, full_matrices=False)",
            "A_k = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k]",
            "torch.linalg.matrix_norm(A - A_k, ord=2) == S[k]     # Eckart-Young",
            "U, S, V = torch.svd_lowrank(W, q=8)   # randomized, top 8 only",
            f"largest relative error against exact σ: {fmt(n['lowrank_error'])}",
            colors={4: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("In code: svd, keep k columns, k values and k rows. The spectral error is S[k].")
        self.play(FadeIn(rows[3:]))
        self.say("For big matrices, svd_lowrank finds only the top values.")
        self.say("It uses a few random passes instead of the full decomposition.")
        self.say("Low rank is everywhere in deep learning.")
        self.say("LoRA adds a rank-r update B @ A to frozen weights.")
        self.say("PCA and the compression of layers start from the SVD too.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("A = U Σ Vᵀ: turn, stretch along the axes, turn", 26),
            self.words("σ1 ≥ σ2 ≥ …: how much A stretches each direction", 26),
            self.words("keep k layers: the best rank-k copy, with spectral error σ(k+1)", 26),
            self.words("rank counts the σ above a tolerance, not the non-zero ones", 26),
            self.words(
                "for gradients, svdvals is safe; U and V break at equal σ",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Every matrix, as a few stretches you can rank.")
        self.wait(1)
