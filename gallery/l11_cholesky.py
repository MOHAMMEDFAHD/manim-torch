"""L.11 Cholesky factorization.

Goal: a symmetric positive-definite matrix A has a lower-triangular square
root, A = L L^T. L is built one entry at a time from square roots and
divisions. As a map, L scales and then shears, and it turns the unit circle
into A's ellipse and white noise into noise with covariance A.

Misunderstanding it corrects: that a symmetric matrix with all positive
entries is positive-definite. [[1, 2], [2, 1]] has only positive entries,
but x^T A x is negative for x = (1, -1), and Cholesky stops at the square
root of a negative number.

Steps: A and its ellipse, drawn from its eigenvalues; L entry by entry; the
unit circle scaled, then sheared, onto the ellipse; a cloud of standard
normal samples becoming correlated; the misconception; a semi-definite
matrix and the jitter fix; cholesky_solve and the log-determinant;
MultivariateNormal and the reparameterization trick.

Design choices: A's ellipse is yellow and stays where it is, so the circle
can be seen landing on it. The circle and the samples are blue. The square
root of a negative number is vermilion.

Limits: only 2 x 2 matrices are drawn. Complex Hermitian matrices, where
A = L L^H, are not shown.

Sources: PyTorch docs for ``torch.linalg.cholesky``,
``torch.linalg.cholesky_ex``, ``torch.cholesky_solve`` and
``torch.distributions.MultivariateNormal``; Trefethen and Bau, Numerical
Linear Algebra, lecture 23; Rasmussen and Williams, Gaussian Processes for
Machine Learning, appendix A.4. Encyclopedia entry L.11.

Render it with:

    manim -qm gallery/l11_cholesky.py CholeskyFilm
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
    ApplyMatrix,
    Circle,
    Create,
    Dot,
    Ellipse,
    FadeIn,
    FadeOut,
    Flash,
    NumberPlane,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

A_VALUES = [[4.0, 2.0], [2.0, 3.0]]
B_RHS = [6.0, 5.0]
NOT_PD = [[1.0, 2.0], [2.0, 1.0]]
SEMI = [[1.0, 1.0], [1.0, 1.0]]
JITTER = 1e-6
SAMPLES = 400
SEED = 0


def l11_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(A_VALUES, dtype=torch.float64)
    low = torch.linalg.cholesky(a)
    eigvals, eigvecs = torch.linalg.eigh(a)
    diag = torch.diag(low.diagonal())
    shear = low @ torch.linalg.inv(diag)

    g = torch.Generator().manual_seed(SEED)
    z = torch.randn(2, SAMPLES, generator=g, dtype=torch.float64)
    x = low @ z

    bad = torch.tensor(NOT_PD, dtype=torch.float64)
    try:
        torch.linalg.cholesky(bad)
        error = ""
    except RuntimeError as e:
        error = str(e).split(" (")[0].removeprefix("linalg.cholesky: ")
    direction = torch.tensor([1.0, -1.0], dtype=torch.float64)

    semi = torch.tensor(SEMI, dtype=torch.float64)
    semi_info = int(torch.linalg.cholesky_ex(semi).info)
    jittered = torch.linalg.cholesky(semi + JITTER * torch.eye(2, dtype=torch.float64))

    b = torch.tensor(B_RHS, dtype=torch.float64)[:, None]
    mvn = torch.distributions.MultivariateNormal(torch.zeros(2, dtype=torch.float64), a)
    return {
        "a": a,
        "l": low,
        "llt_ok": bool(torch.allclose(low @ low.T, a)),
        "eigvals": eigvals.tolist(),
        "angle": math.atan2(eigvecs[1, 1].item(), eigvecs[0, 1].item()),
        "diag": diag,
        "shear": shear,
        "z_cov": torch.cov(z),
        "x_cov": torch.cov(x),
        "z": z,
        "x": x,
        "bad_under_root": (bad[1, 1] - (bad[1, 0] / bad[0, 0].sqrt()) ** 2).item(),
        "bad_l21": (bad[1, 0] / bad[0, 0].sqrt()).item(),
        "bad_error": error,
        "bad_info": int(torch.linalg.cholesky_ex(bad).info),
        "bad_eigvals": torch.linalg.eigvalsh(bad).tolist(),
        "bad_quad": (direction @ bad @ direction).item(),
        "semi_info": semi_info,
        "jittered": jittered,
        "solve": torch.cholesky_solve(b, low).squeeze().tolist(),
        "solve_ok": bool(torch.allclose(torch.cholesky_solve(b, low), torch.linalg.solve(a, b))),
        "logdet_l": (2 * low.diagonal().log().sum()).item(),
        "logdet": torch.logdet(a).item(),
        "mvn_ok": bool(torch.allclose(mvn.scale_tril, low)),
    }


def vec(values: list[float]) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in values) + ")"


class CholeskyFilm(Film):
    """The L.11 film: A = L L^T, as numbers and as a map."""

    film_id = "l11_cholesky"
    title = "L.11  Cholesky factorization"

    def construct(self) -> None:
        """Play the film."""
        self.n = l11_numbers()
        self.theme = get_theme()
        self.promise()
        self.ellipse()
        self.entries()
        self.circle_to_ellipse()
        self.cloud()
        self.not_positive_definite()
        self.semi_definite()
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

    def plane(self, half_w: float, half_h: float, unit: float, center: Any) -> NumberPlane:
        """A grid from -half_w to half_w and -half_h to half_h, centred at center."""
        t = self.theme
        return NumberPlane(
            x_range=[-half_w, half_w, 1],
            y_range=[-half_h, half_h, 1],
            x_length=2 * half_w * unit,
            y_length=2 * half_h * unit,
            background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.22},
            axis_config={"stroke_color": t.stroke_color, "stroke_opacity": 0.55},
        ).move_to(center)

    def a_ellipse(self, plane: NumberPlane, radius: float = 1.0) -> Ellipse:
        """A's ellipse x^T A^-1 x = radius^2, drawn from its eigenvalues."""
        n, unit = self.n, plane.get_x_unit_size()
        small, big = (math.sqrt(v) for v in n["eigvals"])
        return (
            Ellipse(
                width=2 * big * radius * unit,
                height=2 * small * radius * unit,
                color=self.theme.highlight_color,
                stroke_width=4,
            )
            .rotate(n["angle"])
            .move_to(plane.c2p(0, 0))
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A = L Lᵀ: a square root for a covariance matrix.", 30),
            self.words(
                "Built by hand, then seen as a map.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Cholesky is how PyTorch samples from a Gaussian, and why it never needs a swap.")
        self.play(FadeOut(lines))

    # 1. A and its ellipse.
    def ellipse(self) -> None:
        """Storyboard 1: A and its covariance ellipse."""
        n, t = self.n, self.theme
        plane = self.plane(3.5, 2.6, 1.0, LEFT * 3.0 + DOWN * 0.3)
        a = VGroup(self.mono("A =", 28), BracketMatrix(n["a"], font_size=30)).arrange(
            RIGHT, buff=0.25
        )
        a.move_to(RIGHT * 3.6 + UP * 1.3)
        self.play(Create(plane), FadeIn(a))
        self.say("A is symmetric: the 2 above the diagonal matches the 2 below it.")
        shape = self.a_ellipse(plane)
        self.play(Create(shape), run_time=1.5)
        small, big = n["eigvals"]
        facts = (
            VGroup(
                self.mono(f"eigenvalues {fmt(small)} and {fmt(big)}", 22),
                self.mono("both positive: positive-definite", 22, t.highlight_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.25)
            .next_to(a, DOWN, buff=0.6)
        )
        self.play(FadeIn(facts[0]))
        self.say(
            "Read as a covariance, A has an ellipse. Its axes come from the eigenvalues (L.13)."
        )
        self.play(FadeIn(facts[1]))
        self.say("Both are positive, so the ellipse is a real ellipse. A is positive-definite.")
        self.say("That is exactly when Cholesky works.")
        self.plane_ = plane
        self.shape = shape
        self.play(FadeOut(a), FadeOut(facts))

    # 2. L entry by entry.
    def entries(self) -> None:
        """Storyboard 2: L from square roots and divisions."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        a = BracketMatrix(n["a"], font_size=26)
        low = BracketMatrix(n["l"], font_size=26)
        for cell in (low.cell(0, 0), low.cell(1, 0), low.cell(1, 1)):
            cell.become(self.words("?", 26, t.muted_text_color).move_to(cell))
        row = (
            VGroup(self.mono("A =", 24), a, self.mono("L =", 24), low)
            .arrange(RIGHT, buff=0.25)
            .move_to(RIGHT * 3.75 + UP * 1.6)
        )
        row[2].shift(RIGHT * 0.2)
        row[3].shift(RIGHT * 0.2)
        self.play(FadeIn(row))
        self.say("We want a lower-triangular L with L times its transpose equal to A.")
        l11, l21, l22 = n["l"][0, 0].item(), n["l"][1, 0].item(), n["l"][1, 1].item()
        a22 = n["a"][1, 1].item()
        steps = [
            ((0, 0), (0, 0), f"ℓ11 = √a11 = √{fmt(n['a'][0, 0].item())} = {fmt(l11)}"),
            (
                (1, 0),
                (1, 0),
                f"ℓ21 = a21 / ℓ11 = {fmt(n['a'][1, 0].item())} / {fmt(l11)} = {fmt(l21)}",
            ),
            (
                (1, 1),
                (1, 1),
                f"ℓ22 = √(a22 - ℓ21²) = √({fmt(a22)} - {fmt(l21 * l21)}) = {fmt(l22)}",
            ),
        ]
        said = [
            f"Top left: a11 = ℓ11², so ℓ11 is its square root, {fmt(l11)}.",
            f"Below it: a21 = ℓ21 ℓ11, so divide. ℓ21 = {fmt(l21)}.",
            f"Last: a22 = ℓ21² + ℓ22². Take away what we have, then a square root: {fmt(l22)}.",
        ]
        lines = VGroup()
        for k, ((i, j), (ai, aj), text) in enumerate(steps):
            line = self.mono(text, 18).move_to(RIGHT * 3.9 + UP * (0.3 - 0.5 * k))
            lines.add(line)
            box = SurroundingRectangle(a.cell(ai, aj), color=yellow, buff=0.1)
            self.play(FadeIn(box), FadeIn(line))
            value = self.words(fmt(n["l"][i, j].item()), 26, yellow).move_to(low.cell(i, j))
            self.play(low.cell(i, j).animate.become(value), FadeOut(box))
            self.say(said[k])
        check = VGroup(
            self.mono("torch.linalg.cholesky(A) gives the same L", 18),
            self.mono(f"torch.allclose(L @ L.T, A): {n['llt_ok']}", 18, yellow),
        ).arrange(DOWN, buff=0.2)
        check.move_to(RIGHT * 3.9 + DOWN * 1.5)
        self.play(FadeIn(check))
        self.say("No swaps, no choices. Each entry is found once, about half the work of LU.")
        self.play(FadeOut(row[:3]), FadeOut(lines), FadeOut(check))
        self.low = low

    # 3. Circle to ellipse.
    def circle_to_ellipse(self) -> None:
        """Storyboard 3: L scales, then shears, the unit circle onto the ellipse."""
        n, t = self.n, self.theme
        plane, blue = self.plane_, t.forward_color
        origin = plane.c2p(0, 0)
        self.play(self.low.animate.move_to(RIGHT * 4.2 + UP * 1.6))
        tag = self.mono("L =", 24).next_to(self.low, LEFT, buff=0.25)
        self.play(FadeIn(tag))
        circle = Circle(radius=plane.get_x_unit_size(), color=blue, stroke_width=5).move_to(origin)
        self.play(Create(circle))
        self.say("Now L as a map. Start with the unit circle.")
        parts = (
            VGroup(
                VGroup(self.mono("scale", 22), BracketMatrix(n["diag"], font_size=24)).arrange(
                    DOWN, buff=0.2
                ),
                VGroup(self.mono("shear", 22), BracketMatrix(n["shear"], font_size=24)).arrange(
                    DOWN, buff=0.2
                ),
            )
            .arrange(RIGHT, buff=0.6)
            .move_to(RIGHT * 3.8 + DOWN * 0.8)
        )
        self.play(FadeIn(parts[0]))
        self.play(ApplyMatrix(n["diag"].numpy(), circle, about_point=origin), run_time=2)
        l11, l22 = n["l"][0, 0].item(), n["l"][1, 1].item()
        self.say(f"L's diagonal stretches it: by {fmt(l11)} across, by {fmt(l22)} up.")
        self.play(FadeIn(parts[1]))
        self.play(ApplyMatrix(n["shear"].numpy(), circle, about_point=origin), run_time=2)
        self.say("Then the part below the diagonal shears it, sliding points up as x grows.")
        self.say("It lands exactly on A's ellipse. That is what A = L Lᵀ means as a picture.")
        self.mark_poster()
        self.clear()

    # 4. The cloud.
    def cloud(self) -> None:
        """Storyboard 4: white noise becomes noise with covariance A."""
        n, t = self.n, self.theme
        blue = t.forward_color
        plane = self.plane(7, 6, 0.42, LEFT * 3.4 + DOWN * 0.3)
        z = n["z"].T.tolist()
        dots = VGroup(*(Dot(plane.c2p(*p), radius=0.03, color=blue, fill_opacity=0.8) for p in z))
        ring = Circle(radius=2 * plane.get_x_unit_size(), color=t.stroke_color, stroke_width=2)
        ring.move_to(plane.c2p(0, 0))
        cov = (
            VGroup(self.mono("cov =", 22), BracketMatrix(n["z_cov"], font_size=24, digits=3))
            .arrange(RIGHT, buff=0.2)
            .move_to(RIGHT * 3.8 + UP * 0.6)
        )
        self.play(Create(plane), FadeIn(dots), FadeIn(ring))
        self.play(FadeIn(cov))
        self.say(f"{SAMPLES} samples of z from torch.randn: no direction is special.")
        self.say("Their covariance, from torch.cov, is close to the identity.")
        x = n["x"].T.tolist()
        target = self.a_ellipse(plane, 2.0)
        self.play(
            *(d.animate.move_to(plane.c2p(*p)) for d, p in zip(dots, x, strict=True)),
            ring.animate.become(target),
            run_time=3,
        )
        new = (
            VGroup(self.mono("cov =", 22), BracketMatrix(n["x_cov"], font_size=24, digits=3))
            .arrange(RIGHT, buff=0.2)
            .move_to(cov)
        )
        self.play(cov.animate.become(new))
        self.say("Multiply every sample by L. The cloud leans along A's ellipse.")
        self.say("Its covariance is now close to A. L z has covariance L Lᵀ = A.")
        self.clear()

    # 5. The misconception.
    def not_positive_definite(self) -> None:
        """Misconception: positive entries are not enough."""
        n, t = self.n, self.theme
        red = t.error_color
        bad = VGroup(
            self.mono("B =", 26), BracketMatrix(torch.tensor(NOT_PD), font_size=28)
        ).arrange(RIGHT, buff=0.25)
        rows = CodeLines(
            "ℓ11 = √1 = 1",
            f"ℓ21 = 2 / 1 = {fmt(n['bad_l21'])}",
            f"ℓ22 = √(1 - {fmt(n['bad_l21'] ** 2)}) = √({fmt(n['bad_under_root'])})",
            "torch.linalg.cholesky(B)",
            "# RuntimeError: The factorization could not be completed",
            "#   because the input is not positive-definite",
            f"torch.linalg.cholesky_ex(B).info = {n['bad_info']}",
            colors={2: red, 4: red, 5: red},
            font_size=21,
        )
        VGroup(bad, rows).arrange(RIGHT, buff=0.9).move_to(UP * 0.7)
        self.play(FadeIn(bad))
        self.say(
            "A common belief: a symmetric matrix with all positive entries is positive-definite."
        )
        self.play(FadeIn(rows[:2]))
        self.say("Try it. The first two entries go fine.")
        self.play(FadeIn(rows[2]))
        self.play(Flash(rows[2].get_right() + LEFT * 0.4, color=red, flash_radius=0.4))
        self.say(f"Then the square root of {fmt(n['bad_under_root'])}. There is no real L.")
        self.play(FadeIn(rows[3:]))
        self.say(f"PyTorch raises. cholesky_ex returns info = {n['bad_info']}, where it stopped.")
        why = self.mono(
            f"eigenvalues {fmt(n['bad_eigvals'][0])} and {fmt(n['bad_eigvals'][1])}"
            f"     x = (1, -1):  xᵀ B x = {fmt(n['bad_quad'])}",
            21,
            red,
        ).move_to(DOWN * 1.6)
        self.play(FadeIn(why))
        self.say("B has a negative eigenvalue. Along (1, -1), xᵀ B x is negative.")
        self.say("Positive-definite is about directions, not about the signs of the entries.")
        self.clear()

    def semi_definite(self) -> None:
        """Edge case: semi-definite, and the jitter fix."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "C = [[1, 1], [1, 1]]        # eigenvalues 0 and 2",
            f"torch.linalg.cholesky_ex(C).info = {n['semi_info']}",
            f"torch.linalg.cholesky(C + {fmt(JITTER)} * I)",
            *(f"# {line}" for line in self.matrix_lines(n["jittered"])),
            colors={1: t.error_color, 3: t.highlight_color, 4: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.5)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: C is only semi-definite. One eigenvalue is exactly 0.")
        self.say("ℓ22 would be the square root of 0, and Cholesky refuses that too.")
        self.play(FadeIn(rows[2:]))
        self.say(f"The usual fix adds a tiny {fmt(JITTER)} to the diagonal, called jitter.")
        self.say("Gaussian process code does this all the time. ℓ22 is then small, but real.")
        self.clear()

    def matrix_lines(self, m: torch.Tensor) -> list[str]:
        """A small matrix as lines of text."""
        return ["[" + ", ".join(fmt(v + 0.0) for v in row) + "]" for row in m.tolist()]

    def code_beat(self) -> None:
        """Solving, the log-determinant, and a deep-learning use."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "L = torch.linalg.cholesky(A)",
            f"torch.cholesky_solve(b, L)       # b = {vec(B_RHS)} -> x = {vec(n['solve'])}",
            f"same as torch.linalg.solve: {n['solve_ok']}",
            f"2 * L.diagonal().log().sum() = {fmt(n['logdet_l'])}   # log det A",
            f"torch.logdet(A)              = {fmt(n['logdet'])}",
            "# deep learning",
            "MultivariateNormal(mu, A).scale_tril == L: " + str(n["mvn_ok"]),
            "x = mu + L @ z      # rsample: gradients flow into mu and L",
            colors={2: t.highlight_color, 4: t.highlight_color, 7: t.highlight_color},
            font_size=19,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("With L, solving A x = b is two triangular solves: cholesky_solve.")
        self.play(FadeIn(rows[3:5]))
        self.say("And log det A is twice the sum of the logs of L's diagonal. No overflow.")
        self.play(FadeIn(rows[5:]))
        self.say("In deep learning: torch.distributions.MultivariateNormal stores L, not A.")
        self.say(
            "It samples mu + L z, so gradients reach the covariance: the reparameterization trick."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("A = L Lᵀ for symmetric positive-definite A", 26),
            self.words("L entry by entry: square roots on the diagonal, divisions below", 26),
            self.words("as a map, L scales then shears: circle to A's ellipse", 26),
            self.words("L z turns white noise into noise with covariance A", 26),
            self.words(
                "positive entries are not enough: B = [[1, 2], [2, 1]] fails",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("A square root you can build by hand, and sample with.")
        self.wait(1)
