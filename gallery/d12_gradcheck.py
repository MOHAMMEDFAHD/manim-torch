"""D.12 Custom autograd functions and gradient checking.

Goal: a torch.autograd.Function lets you write your own backward, and
gradcheck tells you whether you got it right. It builds the Jacobian twice:
once from your backward, one row per vector-Jacobian product, and once from
central differences, one column per nudge of ±ε. Then it checks every cell
against |J_analytic - J_numeric| ≤ atol + rtol·|J_numeric|.

Misunderstanding it corrects: that softmax is elementwise, like a sigmoid, so
its backward is g · y · (1 - y). That gets the diagonal right and every other
cell wrong: each softmax output depends on every input.

Steps: a custom Softmax with forward and backward; the analytic Jacobian
filled row by row with basis vectors; the numeric Jacobian filled column by
column with ±ε nudges; the cells compared under the tolerance; the
elementwise bug and its red off-diagonal cells; the same correct backward
failing in float32; two cells of diag(y) - y yᵀ worked out by hand; a
backward returning one gradient too many, and gradcheck given no input
that requires grad; gradgradcheck for the second derivative; a
straight-through estimator, whose backward is wrong on purpose.

Design choices: the analytic Jacobian is orange, because it comes from the
backward pass; the numeric one is blue, because it comes from forward passes
only. A cell that fails is boxed in vermilion and the word "fails" confirms
it. The two matrices sit side by side so matching cells line up.

Sources: PyTorch docs for ``torch.autograd.Function``,
``ctx.save_for_backward``, ``torch.autograd.gradcheck`` and
``torch.autograd.gradgradcheck`` (defaults eps = 1e-6, atol = 1e-5,
rtol = 1e-3, read from their signatures); Bengio, Léonard and Courville,
Estimating or Propagating Gradients Through Stochastic Neurons (2013).
Encyclopedia entry D.12, https://deepmanim.org/concepts/d12.

Render it with:

    manim -qm gallery/d12_gradcheck.py GradcheckFilm
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    FadeIn,
    FadeOut,
    Line,
    SurroundingRectangle,
    Text,
    Transform,
    VGroup,
    Write,
)
from torch.autograd import gradcheck, gradgradcheck
from torch.autograd.gradcheck import GradcheckError

from _film import Film
from manim_torch import CodePanel, get_theme
from manim_torch.core.format import fmt

X = [1.0, 2.0, 0.5]
N = len(X)

CODE = """
import torch
class Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = x.softmax(-1)
        ctx.save_for_backward(y)
        return y
    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        return y * (g - (g * y).sum())
x = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64, requires_grad=True)
print(torch.autograd.gradcheck(Softmax.apply, (x,)))
"""


class Softmax(torch.autograd.Function):
    """Softmax with its backward written by hand: y · (g - ⟨g, y⟩)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        """Compute softmax and keep y for the backward."""
        y = x.softmax(-1)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        """The vector-Jacobian product of softmax."""
        (y,) = ctx.saved_tensors
        return y * (g - (g * y).sum())


class ElementwiseSoftmax(torch.autograd.Function):
    """The same forward, with the backward of an elementwise sigmoid: wrong."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        """Compute softmax and keep y for the backward."""
        y = x.softmax(-1)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        """G · y · (1 - y): only the diagonal of the true Jacobian."""
        (y,) = ctx.saved_tensors
        return g * y * (1 - y)


class TwoGradients(torch.autograd.Function):
    """A backward that returns one gradient too many."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        """Double x."""
        return x * 2

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Two gradients for one input: PyTorch refuses."""
        return g * 2, g


class StraightThrough(torch.autograd.Function):
    """Round in forward, pass the gradient through unchanged in backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        """Round to the nearest integer."""
        return x.round()

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        """Pretend round was the identity."""
        return g


ROUNDED = [0.4, 1.6]


def analytic(fn: Any, x: torch.Tensor) -> torch.Tensor:
    """The Jacobian from fn's backward, one row per basis vector."""
    rows = []
    for i in range(N):
        e = torch.zeros(N, dtype=x.dtype)
        e[i] = 1.0
        (row,) = torch.autograd.grad(fn(x), x, e)
        rows.append(row)
    return torch.stack(rows)


def numeric(x: torch.Tensor, eps: float) -> torch.Tensor:
    """The Jacobian from central differences, one column per input."""
    cols = []
    with torch.no_grad():
        for j in range(N):
            e = torch.zeros(N, dtype=x.dtype)
            e[j] = eps
            cols.append(((x + e).softmax(-1) - (x - e).softmax(-1)) / (2 * eps))
    return torch.stack(cols, 1)


def fails(ja: torch.Tensor, jn: torch.Tensor, atol: float, rtol: float) -> list[list[bool]]:
    """Which cells break |ja - jn| ≤ atol + rtol·|jn|."""
    return ((ja - jn).abs() > atol + rtol * jn.abs()).tolist()


def d12_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    defaults = inspect.signature(gradcheck).parameters
    eps, atol, rtol = (defaults[k].default for k in ("eps", "atol", "rtol"))
    x = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    ja, jn = analytic(Softmax.apply, x), numeric(x.detach(), eps)
    jb = analytic(ElementwiseSoftmax.apply, x)
    try:
        gradcheck(ElementwiseSoftmax.apply, (x,))
        bug_message = ""
    except GradcheckError as e:
        bug_message = str(e).splitlines()[0].rstrip(",")
    x32 = x.detach().float().requires_grad_()
    j32 = numeric(x32.detach(), eps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the float32 warning the film quotes
        passes32 = gradcheck(Softmax.apply, (x32,), raise_exception=False)
    y = x.detach().softmax(-1)
    try:
        TwoGradients.apply(torch.ones(2, requires_grad=True)).sum().backward()
        too_many = ""
    except RuntimeError as e:
        too_many = str(e)
    try:
        gradcheck(lambda t: t * 2, (torch.ones(2, dtype=torch.float64),))
        no_input = ""
    except ValueError as e:
        no_input = str(e).split(",")[0]
    r1 = torch.tensor(ROUNDED, requires_grad=True)
    r1.round().sum().backward()
    r2 = torch.tensor(ROUNDED, requires_grad=True)
    ste = StraightThrough.apply(r2)
    ste.sum().backward()
    assert r1.grad is not None and r2.grad is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ste_check = gradcheck(
            StraightThrough.apply,
            (torch.tensor(ROUNDED, dtype=torch.float64, requires_grad=True),),
            raise_exception=False,
        )
    return {
        "y": y.tolist(),
        "hand": torch.diag(y) - torch.outer(y, y),
        "too_many": too_many,
        "no_input": no_input,
        "round_grad": r1.grad.tolist(),
        "ste_out": ste.tolist(),
        "ste_grad": r2.grad.tolist(),
        "ste_check": ste_check,
        "eps": eps,
        "atol": atol,
        "rtol": rtol,
        "analytic": ja,
        "numeric": jn,
        "gap": (ja - jn).abs().max().item(),
        "fails": fails(ja, jn, atol, rtol),
        "passes": gradcheck(Softmax.apply, (x,)),
        "buggy": jb,
        "bug_fails": fails(jb, jn, atol, rtol),
        "bug_message": bug_message,
        "numeric32": j32.double(),
        "gap32": (ja - j32.double()).abs().max().item(),
        "fails32": fails(ja, j32.double(), atol, rtol),
        "passes32": passes32,
        "second": gradgradcheck(Softmax.apply, (x,)),
    }


def vec(v: list[float]) -> str:
    """A short list as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(a + 0.0) for a in v) + ")"


class GradcheckFilm(Film):
    """The D.12 film: two Jacobians side by side, compared cell by cell."""

    film_id = "d12_gradcheck"
    title = "D.12  Custom autograd functions and gradient checking"

    def construct(self) -> None:
        """Play the film."""
        self.n = d12_numbers()
        self.theme = get_theme()
        self.promise()
        self.custom_function()
        self.two_jacobians()
        self.compare()
        self.elementwise_bug()
        self.single_precision()
        self.by_hand()
        self.mistakes()
        self.second_order()
        self.straight_through()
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

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("Write your own backward. Then prove it right.", 30),
            self.words(
                "gradcheck builds the Jacobian twice and compares.", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("A hand-written backward is easy to get subtly wrong. gradcheck catches it.")
        self.say("We build both Jacobians, break the backward on purpose, and watch it fail.")
        self.play(FadeOut(lines))

    def custom_function(self) -> None:
        """Storyboard 1: the custom Function."""
        panel = CodePanel(CODE, font_size=17).move_to(UP * 0.4)
        self.panel = panel
        self.play(FadeIn(panel))
        self.say("A custom autograd.Function: softmax with a backward we write ourselves.")
        self.play(panel.focus(4))
        self.say("forward computes y and saves it: the backward will need it.")
        self.play(panel.focus(10))
        self.say("backward gets the gradient g of the output and returns y · (g − ⟨g, y⟩).")
        self.play(panel.focus(12), panel.output())
        self.say("gradcheck says True. Let's see what it checked.")
        self.clear()

    # 2 to 4. Two Jacobians.
    def matrix(self, values: torch.Tensor, color: str, center: Any) -> VGroup:
        """A 3 x 3 matrix of numbers, with brackets."""
        cells = VGroup(*(self.code(fmt(v + 0.0), 22, color) for v in values.flatten().tolist()))
        for k, cell in enumerate(cells):
            i, j = divmod(k, N)
            cell.move_to(center + RIGHT * (j - 1) * 1.6 + DOWN * (i - 1) * 0.75)
        h = 2.3
        left = cells.get_left()[0] - 0.25
        right = cells.get_right()[0] + 0.25
        y = cells.get_center()[1]
        brackets = VGroup()
        for x, d in ((left, 1), (right, -1)):
            top, bottom = [x, y + h / 2, 0], [x, y - h / 2, 0]
            brackets.add(
                Line(top, bottom, color=self.theme.stroke_color),
                Line(top, [x + 0.15 * d, top[1], 0], color=self.theme.stroke_color),
                Line(bottom, [x + 0.15 * d, bottom[1], 0], color=self.theme.stroke_color),
            )
        group = VGroup(cells, brackets)
        group.cells = cells
        return group

    def two_jacobians(self) -> None:
        """Storyboard 2 and 3: rows from VJPs, columns from nudges."""
        n, t = self.n, self.theme
        g, f = t.gradient_color, t.forward_color
        a_center, n_center = LEFT * 3.4 + UP * 1.0, RIGHT * 3.4 + UP * 1.0
        self.left = self.matrix(n["analytic"], g, a_center)
        self.right = self.matrix(n["numeric"], f, n_center)
        self.left_label = self.words("analytic J: your backward", 24, g).next_to(
            self.left, UP, buff=0.4
        )
        self.right_label = self.words("numeric J: forward passes only", 24, f).next_to(
            self.right, UP, buff=0.4
        )
        self.play(
            FadeIn(self.left[1]),
            FadeIn(self.right[1]),
            FadeIn(self.left_label),
            FadeIn(self.right_label),
        )
        self.say("Two Jacobians of the same softmax at x = (1, 2, 0.5), built two different ways.")
        how = self.code("grad(y, x, e_i) → row i", 20, g).next_to(self.left, DOWN, buff=0.4)
        self.play(FadeIn(how))
        for i in range(N):
            self.play(FadeIn(self.left.cells[N * i : N * i + N]), run_time=0.7)
        self.say("Run the backward with e₁, e₂, e₃ as g. Each call gives one row of J.")
        nudge = self.code("nudge x_j by ±ε → column j", 20, f)
        nudge.next_to(self.right, DOWN, buff=0.4)
        self.play(FadeIn(nudge))
        for j in range(N):
            self.play(
                FadeIn(VGroup(*(self.right.cells[N * i + j] for i in range(N)))), run_time=0.7
            )
        self.say(
            f"Nudge one input by ±ε = {fmt(n['eps'])} and see how all outputs move: one column."
        )
        self.say("This side never calls our backward. It only runs forward.")
        self.how = VGroup(how, nudge)

    def compare(self) -> None:
        """Storyboard 4: the tolerance, cell by cell."""
        n, t = self.n, self.theme
        rule = self.code(
            f"|J_analytic − J_numeric| ≤ {fmt(n['atol'])} + {fmt(n['rtol'])} · |J_numeric|",
            22,
            t.highlight_color,
        ).move_to(DOWN * 1.1)
        self.play(FadeOut(self.how), FadeIn(rule))
        self.say("gradcheck compares every cell against this tolerance.")
        for k in range(N * N):
            boxes = VGroup(
                SurroundingRectangle(self.left.cells[k], color=t.highlight_color, buff=0.08),
                SurroundingRectangle(self.right.cells[k], color=t.highlight_color, buff=0.08),
            )
            self.play(FadeIn(boxes), run_time=0.25)
            self.play(FadeOut(boxes), run_time=0.2)
        verdict = self.code(f"largest gap {fmt(n['gap'])}  →  gradcheck: {n['passes']}", 22)
        verdict.next_to(rule, DOWN, buff=0.3)
        self.play(FadeIn(verdict))
        self.say(
            f"The largest gap is {fmt(n['gap'])}, far inside the tolerance. All nine cells pass."
        )
        self.mark_poster()
        self.say(
            "Note the off-diagonal cells: they are not zero. Each output depends on every input."
        )
        self.rule, self.verdict = rule, verdict

    def red_boxes(self, matrix: VGroup, mask: list[list[bool]]) -> VGroup:
        """Vermilion boxes around the cells that fail."""
        return VGroup(
            *(
                SurroundingRectangle(
                    matrix.cells[N * i + j], color=self.theme.error_color, buff=0.08
                )
                for i in range(N)
                for j in range(N)
                if mask[i][j]
            )
        )

    def elementwise_bug(self) -> None:
        """Storyboard 5 and the misconception: softmax treated as elementwise."""
        n, t = self.n, self.theme
        bad = self.matrix(n["buggy"], t.gradient_color, self.left[1].get_center())
        line = self.code(
            "return g * y * (1 - y)   # as if softmax were elementwise", 20, t.error_color
        )
        line.move_to(DOWN * 1.1)
        self.play(FadeOut(self.rule), FadeOut(self.verdict), FadeIn(line))
        self.say(
            "Now a common mistake: treat softmax like a sigmoid, with backward g · y · (1 − y)."
        )
        self.play(Transform(self.left.cells, bad.cells))
        self.say("The diagonal still matches. Every off-diagonal cell is 0 instead.")
        boxes = self.red_boxes(self.left, n["bug_fails"])
        count = sum(map(sum, n["bug_fails"]))
        message = self.code(f"# fails: GradcheckError: {n['bug_message']}", 18, t.error_color)
        message.next_to(line, DOWN, buff=0.3)
        self.play(FadeIn(boxes), FadeIn(message))
        self.say(f"{count} of 9 cells fail, and gradcheck raises: {n['bug_message']}.")
        self.say(
            "Softmax isn't elementwise. Its Jacobian is diag(y) − y yᵀ, full of off-diagonal terms."
        )
        good = self.matrix(n["analytic"], t.gradient_color, self.left[1].get_center())
        self.play(
            FadeOut(boxes), FadeOut(message), FadeOut(line), Transform(self.left.cells, good.cells)
        )

    def single_precision(self) -> None:
        """Edge case: the right backward fails in float32."""
        n, t = self.n, self.theme
        low = self.matrix(n["numeric32"], t.forward_color, self.right[1].get_center())
        note = self.code("same correct backward, x in float32", 20, t.highlight_color).move_to(
            DOWN * 1.1
        )
        self.play(FadeIn(note), Transform(self.right.cells, low.cells))
        self.say("Same correct backward. Now run the check in float32.")
        boxes = self.red_boxes(self.right, n["fails32"])
        result = self.code(
            f"largest gap {fmt(n['gap32'])}  →  gradcheck: {n['passes32']}", 20, t.error_color
        ).next_to(note, DOWN, buff=0.3)
        self.play(FadeIn(boxes), FadeIn(result))
        self.say(f"With ε = {fmt(n['eps'])}, float32 rounding swamps the nudge.")
        self.say(f"Every cell fails. The largest gap is {fmt(n['gap32'])}.")
        self.say("The numeric side is wrong, not the backward.")
        self.say("PyTorch warns about it: run gradcheck in float64.")
        self.clear()

    def by_hand(self) -> None:
        """A worked example: two cells of the softmax Jacobian."""
        n, t = self.n, self.theme
        y0, y1, _ = n["y"]
        hand = n["hand"]
        ys = ", ".join(fmt(v, 3) for v in n["y"])
        rows = (
            VGroup(
                self.code(f"y = softmax(1, 2, 0.5) = ({ys})", 22),
                self.code("J = diag(y) − y yᵀ", 22, t.highlight_color),
                self.code(
                    f"J[0, 0] = y₀ (1 − y₀) = {fmt(y0, 3)} × {fmt(1 - y0, 3)} = "
                    f"{fmt(hand[0, 0].item(), 3)}",
                    22,
                    t.gradient_color,
                ),
                self.code(
                    f"J[0, 1] = − y₀ y₁ = − {fmt(y0, 3)} × {fmt(y1, 3)} = "
                    f"{fmt(hand[0, 1].item(), 3)}",
                    22,
                    t.gradient_color,
                ),
                self.code(
                    f"the analytic J had {fmt(n['analytic'][0, 0].item(), 3)} and "
                    f"{fmt(n['analytic'][0, 1].item(), 3)}",
                    22,
                ),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        self.play(FadeIn(rows[:2]))
        self.say(
            "Check two cells by hand. The softmax Jacobian is diag(y) minus y times y transposed."
        )
        self.play(FadeIn(rows[2]))
        self.say(f"On the diagonal: y₀ times 1 minus y₀, {fmt(hand[0, 0].item(), 3)}.")
        self.play(FadeIn(rows[3]))
        self.say(
            f"Off it: minus y₀ y₁, {fmt(hand[0, 1].item(), 3)}. Raising input 1 lowers output 0."
        )
        self.play(FadeIn(rows[4]))
        self.say("Both match what our backward produced.")
        self.say("Every row of this J adds up to 0: the probabilities always sum to 1.")
        self.clear()

    def mistakes(self) -> None:
        """Edge cases: one gradient too many, and nothing that requires grad."""
        n, t = self.n, self.theme
        rows = (
            VGroup(
                self.code(
                    "def backward(ctx, g): return g * 2, g    # one input, two gradients", 20
                ),
                self.code("# RuntimeError: " + n["too_many"].split(" (")[0], 18, t.error_color),
                self.code("# (" + n["too_many"].split(" (")[1], 18, t.error_color),
                self.code("gradcheck(lambda t: t * 2, (torch.ones(2),))", 20),
                self.code(f"# ValueError: {n['no_input']}", 18, t.error_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        self.play(FadeIn(rows[:3]))
        self.say("Edge case: backward must return exactly one gradient per forward input.")
        self.say("Return two for one input, and PyTorch stops with the count it expected.")
        self.play(FadeIn(rows[3:]))
        self.say("And gradcheck needs at least one input with requires_grad=True to check.")
        self.say("Without one there is no Jacobian to build, so it refuses before it starts.")
        self.clear()

    def second_order(self) -> None:
        """Deep-learning use: gradgradcheck, and why custom functions exist."""
        n = self.n
        rows = (
            VGroup(
                self.code("torch.autograd.gradgradcheck(Softmax.apply, (x,))", 22),
                self.code(f"# {n['second']}", 22, self.theme.gradient_color),
                self.code(
                    "# the backward's own Jacobian vs. finite differences",
                    20,
                    self.theme.muted_text_color,
                ),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        self.play(FadeIn(rows))
        self.say("gradgradcheck does the same for the second derivative.")
        self.say("It passes because our backward is built from differentiable ops.")
        self.say(
            "You need that for Hessian products (D.13) and for gradient penalties in GAN training."
        )
        self.say(
            "Custom functions are how fused kernels and more stable backwards get into a model."
        )
        self.say("A gradcheck in float64 belongs in the unit tests of every one of them.")
        self.clear()

    def straight_through(self) -> None:
        """A second use: a backward that is wrong on purpose."""
        n, t = self.n, self.theme
        rows = (
            VGroup(
                self.code(f"x = {ROUNDED};  x.round()  # {vec(n['ste_out'])}", 22),
                self.code(f"gradient of round: {vec(n['round_grad'])}   nothing to learn from", 22),
                self.code("StraightThrough: forward rounds, backward returns g unchanged", 22),
                self.code(f"gradient: {vec(n['ste_grad'])}", 22, t.gradient_color),
                self.code(f"gradcheck(StraightThrough.apply, ...)  # {n['ste_check']}", 22),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        rows[1].set_color(t.error_color)
        rows[4].set_color(t.highlight_color)
        self.play(FadeIn(rows[:2]))
        self.say("One more use. Rounding is flat almost everywhere, so its gradient is 0.")
        self.say("0.4 rounds to 0 and 1.6 to 2, and nudging either changes nothing.")
        self.say(
            "A network that rounds its weights, to make them small integers, could never learn."
        )
        self.play(FadeIn(rows[2:4]))
        self.say("A custom Function rounds in forward but passes g straight through in backward.")
        self.play(FadeIn(rows[4]))
        self.say("gradcheck says False, and that is expected: the backward lies on purpose.")
        self.say("Quantization-aware training is built on this straight-through trick.")
        self.say("So gradcheck tells you the backward is exact, not that it is the one you want.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("your backward gives J row by row: one VJP per basis vector", 26),
            self.words("finite differences give J column by column: one ±ε nudge per input", 26),
            self.words("gradcheck compares every cell within atol + rtol·|J|", 26),
            self.words("run it in float64; float32 fails even a correct backward", 26),
            self.words(
                "one gradient per input; a deliberate lie, like straight-through, fails", 26
            ),
            self.words(
                "softmax is not elementwise: check the off-diagonals",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Never trust a hand-written backward until gradcheck agrees.")
        self.wait(1)
