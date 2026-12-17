"""T.10 Element-wise and special functions.

Goal: an element-wise function treats every number on its own. Each input
goes through the same curve and lands in the same place in the output, so
the output has the input's shape. Because no output looks at any other
input, the Jacobian is diagonal: backward multiplies by f'(x), one number
per element, never a full matrix.

Misunderstanding it corrects: that since 0 · log 0 is 0 in maths, you can
write x * torch.log(y) and get 0 there. torch.log(0) is -inf, and 0 times
-inf is nan, so the entropy of [0.5, 0.5, 0] comes out nan.
torch.special.xlogy uses the convention 0 · log 0 = 0 and gives log 2.

Steps: five inputs, the graph of erf, and the outputs; each input carried
to the axis, up to the curve and across to its output; the curve changed to
exp, gammaln (infinite at 0, -1 and -2) and ndtr; the Jacobian of erf, zero
off the diagonal; the misconception; overflow and nan; GELU as x · Φ(x),
with Φ from ndtr.

Design choices: inputs and the curve are blue, the dot travelling through
the curve yellow. An infinite output is vermilion. In the Jacobian the
diagonal is yellow and the zeros are grey.

Limits: binary functions and broadcasting are only named (T.08 covers
broadcasting). Most of torch.special is listed, not drawn.

Sources: PyTorch docs for ``torch.special.erf``, ``torch.special.ndtr``,
``torch.special.gammaln``, ``torch.special.xlogy`` and
``torch.nn.functional.gelu``; Hendrycks and Gimpel, Gaussian Error Linear
Units (2016). Encyclopedia entry T.10.

Render it with:

    manim -qm gallery/t10_elementwise.py ElementwiseFilm
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    ReplacementTransform,
    Text,
    VGroup,
    VMobject,
    Write,
)
from torch.autograd.functional import jacobian

from _film import Film
from manim_torch import BracketMatrix, CodeLines, TextAxes, get_theme
from manim_torch.core.format import fmt

DT = torch.float64
X_RANGE = (-3.0, 3.0)
Y_RANGE = (-2.0, 4.0)
FUNCTIONS: list[tuple[str, Callable[[torch.Tensor], torch.Tensor]]] = [
    ("torch.special.erf", torch.special.erf),
    ("torch.exp", torch.exp),
    ("torch.special.gammaln", torch.special.gammaln),
    ("torch.special.ndtr", torch.special.ndtr),
]


def t10_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.linspace(-2, 2, 5, dtype=DT)
    jac = jacobian(torch.special.erf, x)
    p = torch.tensor([0.5, 0.5, 0.0], dtype=DT)
    g = torch.linspace(-3, 3, 7, dtype=DT)
    return {
        "x": x,
        "outputs": {name: f(x) for name, f in FUNCTIONS},
        "jac": jac,
        "jac_off": (jac - torch.diag(jac.diagonal())).abs().max().item(),
        "erf_slope": (2 / math.sqrt(math.pi) * torch.exp(-(x**2))).tolist(),
        "entropy_log": (-(p * torch.log(p)).sum()).item(),
        "entropy_xlogy": (-torch.special.xlogy(p, p).sum()).item(),
        "log2": math.log(2),
        "zero_log_zero": (torch.tensor(0.0) * torch.log(torch.tensor(0.0))).item(),
        "exp89_f32": torch.exp(torch.tensor(89.0)).item(),
        "exp89_f64": torch.exp(torch.tensor(89.0, dtype=DT)).item(),
        "log_neg": torch.log(torch.tensor(-1.0)).item(),
        "gelu_ok": bool(torch.allclose(F.gelu(g), g * torch.special.ndtr(g))),
        "gelu_tanh_gap": (F.gelu(g, approximate="tanh") - F.gelu(g)).abs().max().item(),
    }


class ElementwiseFilm(Film):
    """The T.10 film: one curve, applied to every number."""

    film_id = "t10_elementwise"
    title = "T.10  Element-wise and special functions"

    def construct(self) -> None:
        """Play the film."""
        self.n = t10_numbers()
        self.theme = get_theme()
        self.promise()
        self.through_the_curve()
        self.swap_functions()
        self.diagonal()
        self.xlogy()
        self.overflow()
        self.gelu()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def curve(self, f: Callable[[torch.Tensor], torch.Tensor]) -> VGroup:
        """The graph of f inside the axes, broken where it leaves them."""
        xs = torch.linspace(*X_RANGE, 1201, dtype=DT)
        ys = f(xs)
        pieces, run = VGroup(), []
        for x, y in zip(xs.tolist(), ys.tolist(), strict=True):
            if math.isfinite(y) and Y_RANGE[0] <= y <= Y_RANGE[1]:
                run.append(self.axes.c2p(x, y))
            elif run:
                pieces.add(self.piece(run))
                run = []
        if run:
            pieces.add(self.piece(run))
        return pieces

    def piece(self, points: list[Any]) -> VMobject:
        """One unbroken stretch of a curve."""
        line = VMobject(color=self.theme.forward_color, stroke_width=4)
        return line.set_points_as_corners(points) if len(points) > 1 else line

    def column(self, values: torch.Tensor, x: float) -> BracketMatrix:
        """Values as a bracketed column, centred at x."""
        col = BracketMatrix(values, font_size=24, row_height=0.62)
        return col.move_to(RIGHT * x + UP * 0.2)

    def outputs(self, values: torch.Tensor) -> BracketMatrix:
        """The output column, beside the axes on the right."""
        col = self.column(values, 5.7)
        for i, v in enumerate(values.tolist()):
            if not math.isfinite(v):
                col.cell(i).set_color(self.theme.error_color)
        return col

    def trip(self, i: int, value: float, out: BracketMatrix, run_time: float) -> None:
        """Carry input i to the axis, up to the curve, and across to output i."""
        x = float(self.n["x"][i])
        dot = Dot(self.inputs.cell(i).get_right() + RIGHT * 0.2, color=self.theme.highlight_color)
        top = Y_RANGE[1] if not math.isfinite(value) else min(value, Y_RANGE[1])
        stops = [self.axes.c2p(x, 0), self.axes.c2p(x, top), out.cell(i).get_left() + LEFT * 0.2]
        self.add(dot)
        for stop in stops:
            self.play(dot.animate.move_to(stop), run_time=run_time)
        self.remove(dot)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("An element-wise function treats every number on its own.", 30),
            self.words(
                "Same curve, same shape out, and a diagonal Jacobian.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("exp, log, erf, gelu: most of what a network computes is element-wise.")
        self.play(FadeOut(lines))

    # 1 and 2. Through the curve.
    def through_the_curve(self) -> None:
        """Storyboard 1 and 2: inputs, the graph of erf, outputs."""
        n, t = self.n, self.theme
        self.axes = TextAxes(
            X_RANGE,
            Y_RANGE,
            x_labels=[-2, -1, 1, 2],
            y_labels=[-1, 1, 2, 3],
            x_length=6.6,
            y_length=4.8,
        ).move_to(UP * 0.2)
        self.inputs = self.column(n["x"], -5.7)
        name, f = FUNCTIONS[0]
        values = n["outputs"][name]
        out = self.outputs(values)
        for cell in out.cells:
            cell.set_opacity(0)
        self.graph = self.curve(f)
        self.fname = self.mono(name, 24, t.forward_color).next_to(self.axes, UP, buff=0.2)
        heads = VGroup(
            self.mono("x", 22, t.muted_text_color).next_to(self.inputs, UP, buff=0.25),
            self.mono("f(x)", 22, t.muted_text_color).next_to(out, UP, buff=0.25),
        )
        self.play(FadeIn(self.inputs), Create(self.axes), FadeIn(heads))
        self.play(Create(self.graph), FadeIn(self.fname), FadeIn(out))
        self.say("Five inputs, the graph of erf, and an empty output of the same shape.")
        self.trip(3, float(values[3]), out, 0.7)
        self.play(out.cell(3).animate.set_opacity(1))
        self.say(
            f"Take x = {fmt(float(n['x'][3]))}: down to the axis, up to the curve, across. "
            f"erf(1) = {fmt(float(values[3]))}."
        )
        for i in (0, 1, 2, 4):
            self.trip(i, float(values[i]), out, 0.3)
            self.play(out.cell(i).animate.set_opacity(1), run_time=0.3)
        self.say("Every input takes the same trip on its own. None of them sees the others.")
        self.mark_poster()
        self.out = out

    # 3. Other functions.
    def swap_functions(self) -> None:
        """Storyboard 3: exp, gammaln and ndtr through the same machinery."""
        n, t = self.n, self.theme
        said = {
            "torch.exp": "Swap the curve for exp. Same inputs, same trips, new outputs.",
            "torch.special.gammaln": "gammaln, the log of the gamma function, is inf at 0, -1, -2.",
            "torch.special.ndtr": "ndtr is the normal distribution's CDF: Φ(0) = 0.5.",
        }
        for name, f in FUNCTIONS[1:]:
            graph = self.curve(f)
            fname = self.mono(name, 24, t.forward_color).move_to(self.fname)
            out = self.outputs(n["outputs"][name])
            self.play(
                ReplacementTransform(self.graph, graph),
                ReplacementTransform(self.fname, fname),
                run_time=1.5,
            )
            self.play(ReplacementTransform(self.out, out))
            self.say(said[name])
            if name == "torch.special.gammaln":
                self.say("So three outputs come out inf. Element-wise means each one fails alone.")
            self.graph, self.fname, self.out = graph, fname, out
        self.clear()

    # 4. The diagonal Jacobian.
    def diagonal(self) -> None:
        """Storyboard 4: the Jacobian of erf is diagonal."""
        n, t = self.n, self.theme
        jac = BracketMatrix(n["jac"], font_size=20, row_height=0.5).move_to(UP * 0.9)
        for i in range(5):
            for j in range(5):
                jac.cell(i, j).set_color(t.highlight_color if i == j else t.muted_text_color)
        name = self.mono("jacobian(erf, x)", 22, t.muted_text_color).next_to(jac, UP, buff=0.3)
        slope = ", ".join(fmt(v) for v in n["erf_slope"])
        rows = CodeLines(
            "f'(x) = 2/√π · exp(-x²)",
            f"# [{slope}]",
            f"largest entry off the diagonal: {fmt(n['jac_off'])}",
            colors={1: t.highlight_color},
            font_size=20,
        ).next_to(jac, DOWN, buff=0.45)
        self.play(FadeIn(jac), FadeIn(name))
        self.say("The Jacobian: how each output moves when each input moves.")
        self.play(FadeIn(rows))
        self.say("Only the diagonal is non-zero: output i depends on input i alone.")
        self.say("So backward just multiplies the incoming gradient by f'(x), element by element.")
        self.clear()

    def xlogy(self) -> None:
        """The misconception: x * log(y) at 0 is nan, not 0."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "p = torch.tensor([0.5, 0.5, 0.0])",
            f"-(p * torch.log(p)).sum()          # {fmt(n['entropy_log'])}",
            f"0 * torch.log(0)                   # 0 * -inf = {fmt(n['zero_log_zero'])}",
            f"-torch.special.xlogy(p, p).sum()   # {fmt(n['entropy_xlogy'])} = log 2",
            colors={1: t.error_color, 2: t.error_color, 3: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("A common belief: 0 · log 0 is 0, so p * log(p) is safe when p has zeros.")
        self.play(FadeIn(rows[1]))
        self.say("The entropy comes out nan.")
        self.play(FadeIn(rows[2]))
        self.say("torch.log(0) is minus infinity, and 0 times minus infinity is nan, not 0.")
        self.play(FadeIn(rows[3]))
        self.say(
            f"xlogy follows the 0 · log 0 = 0 rule, and gives {fmt(n['log2'])}, which is log 2."
        )
        self.clear()

    def overflow(self) -> None:
        """Edge case: overflow and nan."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.exp(torch.tensor(89.0))                 # {fmt(n['exp89_f32'])}  float32",
            f"torch.exp(torch.tensor(89.0, dtype=float64))  # {fmt(n['exp89_f64'])}",
            f"torch.log(torch.tensor(-1.0))                 # {fmt(n['log_neg'])}",
            colors={0: t.error_color, 2: t.error_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: float32 tops out near 3.4e38. exp(89) is past that, so it is inf.")
        self.play(FadeIn(rows[2]))
        self.say(
            "Outside a function's domain you get nan, and nan spreads through every sum after it."
        )
        self.clear()

    def gelu(self) -> None:
        """A deep-learning use: GELU is x times the normal CDF."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "x = torch.linspace(-3, 3, 7, dtype=torch.float64)",
            f"F.gelu(x) == x * torch.special.ndtr(x): {n['gelu_ok']}",
            f"F.gelu(x, approximate='tanh') differs by up to {fmt(n['gelu_tanh_gap'])}",
            colors={1: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("In deep learning: GELU, the activation in BERT and GPT, is x times Φ(x).")
        self.say(
            "Φ is ndtr, the curve we just drew. Each input is scaled by how likely it is kept."
        )
        self.play(FadeIn(rows[2]))
        self.say("The tanh version is a cheaper approximation of that same curve.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("element-wise: y = f(x) for every number, same shape out", 26),
            self.words("the Jacobian is diagonal: backward multiplies by f'(x)", 26),
            self.words("torch.special: erf, ndtr, gammaln, xlogy and more", 26),
            self.words("one bad input gives one inf or nan, and it spreads", 26),
            self.words(
                "x * log(y) gives nan at 0: use torch.special.xlogy",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("One curve, every number, each on its own.")
        self.wait(1)
