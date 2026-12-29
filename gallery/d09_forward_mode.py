"""D.09 Forward mode and dual numbers.

Goal: forward mode carries a derivative alongside every value, left to right.
Write each number as a + a'ε with ε² = 0; arithmetic on these dual numbers
works out the product rule and the chain rule by itself, so the ε part of
f(x + εv) is exactly J v, a Jacobian-vector product. Seeding v = e₁ gives
the first column of J in one pass; reverse mode instead gives one row per
pass. Forward mode wins when inputs are few and outputs are many.

Misunderstanding it corrects: that forward mode is a finite difference. It
uses no step h and no subtraction: the tangent equals the exact derivative,
while (f(x + h) - f(x)) / h at h = 1e-4 is off in the fourth digit.

Steps: dual-number arithmetic, ε² struck out, giving the product rule and
the rule for sin; x² + 3x at x = 2 worked out by hand in dual numbers;
inputs x = (1, 2) seeded with v = e₁; the pairs flowing
through the product, then sin; the output tangent equal to column 1 of J, and v = e₂
giving column 2; a seed in any direction, (1, 1), giving the sum of the
columns; a finite difference against the exact tangent, and what happens
to it as h shrinks; the grid of
J filled column by column by forward mode and row by row by reverse mode;
the rule of thumb, and a map from 1 number to 1000 whose whole Jacobian
comes from one jvp; a tangent of the wrong shape, refused; how a softmax
changes with its temperature, all classes in one jvp.

Design choices: every node shows its dual number as value + tangent·ε, the
value in blue and the tangent in orange, so both can be seen travelling
together. Every number is read from torch.autograd.forward_ad.

Sources: PyTorch docs for ``torch.autograd.forward_ad`` (``dual_level``,
``make_dual``, ``unpack_dual``), ``torch.func.jvp``, ``torch.func.jacfwd``,
``torch.func.jacrev`` and ``torch.func.linearize``; Guo et al., On
Calibration of Modern Neural Networks (2017). Encyclopedia entry D.09,
https://deepmanim.org/concepts/d09.

Render it with:

    manim -qm gallery/d09_forward_mode.py ForwardModeFilm
"""

from __future__ import annotations

import textwrap
from typing import Any

import torch
import torch.autograd.forward_ad as fwad
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    Line,
    Rectangle,
    RoundedRectangle,
    Text,
    VGroup,
    Write,
)
from torch.func import jacfwd, jacrev, jvp

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

X = (1.0, 2.0)
STEP = 1e-4
WAVES = 1000  # outputs of the one-input example
X_HAND = 2.0
STEPS = (1e-2, 1e-4, 1e-7)
LOGITS = (2.0, 1.0, 0.1)


def f(x: torch.Tensor) -> torch.Tensor:
    """Two inputs, two outputs: (x0 · x1, sin x0)."""
    return torch.stack([x[0] * x[1], torch.sin(x[0])])


def dual_pass(seed: tuple[float, float]) -> dict[str, tuple[float, float]]:
    """One forward-mode pass: (value, tangent) at every node, from forward_ad."""
    x = torch.tensor(X)
    with fwad.dual_level():
        d = fwad.make_dual(x, torch.tensor(seed))
        nodes = {"x0": d[0], "x1": d[1], "mul": d[0] * d[1], "sin": torch.sin(d[0])}
        out = {}
        for key, t in nodes.items():
            p = fwad.unpack_dual(t)
            assert p.tangent is not None
            out[key] = (p.primal.item(), p.tangent.item())
    return out


def d09_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X)
    e1, e2 = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    jac = jacfwd(f)(x)
    finite = (f(x + STEP * e1) - f(x)) / STEP
    try:
        with fwad.dual_level():
            fwad.make_dual(x, torch.tensor([1.0, 0.0, 0.0]))
        wrong = ""
    except RuntimeError as e:
        wrong = str(e).split(" Tensor is")[0]
    k = torch.arange(1, WAVES + 1.0)

    def waves(t: torch.Tensor) -> torch.Tensor:
        return torch.sin(t * k)

    dt = torch.float64
    with fwad.dual_level():
        d = fwad.make_dual(torch.tensor(X_HAND, dtype=dt), torch.tensor(1.0, dtype=dt))
        hand = {}
        for key, node in (("sq", d * d), ("lin", 3 * d), ("out", d * d + 3 * d)):
            p = fwad.unpack_dual(node)
            assert p.tangent is not None
            hand[key] = (p.primal.item(), p.tangent.item())
    diag = torch.tensor([1.0, 1.0])
    # Only the product, whose arithmetic is exact IEEE, so the digits don't depend on the CPU.
    steps = []
    for h in STEPS:
        fd = ((x[0] + h) * x[1] - x[0] * x[1]) / h
        steps.append((h, fd.item()))
    z = torch.tensor(LOGITS, dtype=dt)

    def tempered(temp: torch.Tensor) -> torch.Tensor:
        return torch.softmax(z / temp, -1)

    one = torch.tensor(1.0, dtype=dt)
    dprobs = jvp(tempered, (one,), (one,))[1]
    t0 = torch.tensor(0.3)
    column = jvp(waves, (t0,), (torch.tensor(1.0),))[1]
    return {
        "pass1": dual_pass((1.0, 0.0)),
        "pass2": dual_pass((0.0, 1.0)),
        "jac": jac,
        "jac_rev_same": bool(torch.allclose(jac, jacrev(f)(x))),
        "jvp_e1": jvp(f, (x,), (e1,))[1],
        "jvp_e2": jvp(f, (x,), (e2,))[1],
        "finite": finite,
        "finite_error": (finite - jac[:, 0]).abs().max().item(),
        "wrong": wrong,
        "hand": hand,
        "jvp_diag": jvp(f, (x,), (diag,))[1],
        "steps": steps,
        "probs": tempered(one).tolist(),
        "dprobs": dprobs.tolist(),
        "dprobs_same": bool(torch.allclose(dprobs, jacrev(tempered)(one))),
        "wave_shape": tuple(column.shape),
        "wave_same": bool(torch.allclose(column, jacrev(waves)(t0))),
    }


def dual(value: float, tangent: float) -> str:
    """A dual number written as a + bε."""
    return f"{fmt(value + 0.0)} + {fmt(tangent + 0.0)}ε"


def vec(t: Any) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in torch.as_tensor(t).tolist()) + ")"


class ForwardModeFilm(Film):
    """The D.09 film: values and tangents travelling together."""

    film_id = "d09_forward_mode"
    title = "D.09  Forward mode and dual numbers"

    def construct(self) -> None:
        """Play the film."""
        self.n = d09_numbers()
        self.theme = get_theme()
        self.promise()
        self.algebra()
        self.by_hand()
        self.flow()
        self.any_direction()
        self.not_finite_difference()
        self.columns_and_rows()
        self.rule_of_thumb()
        self.temperature()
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
            self.words("Forward mode carries a derivative next to every value.", 30),
            self.words(
                "One pass gives one column of the Jacobian.", 28, self.theme.highlight_color
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We start with a strange kind of number, then run a small function on it.")
        self.say(
            "The other half of autograd: backward goes right to left; this goes left to right."
        )
        self.play(FadeOut(lines))

    # 1. Dual numbers.
    def algebra(self) -> None:
        """Storyboard 1: dual-number arithmetic with ε² = 0."""
        t = self.theme
        g = t.gradient_color
        rows = VGroup(
            self.code("ε ≠ 0, but ε² = 0", 26, t.highlight_color),
            self.code("(a + a′ε)(b + b′ε) = ab + (a′b + ab′)ε + a′b′ε²", 24),
            self.code("= ab + (a′b + ab′)ε", 24, g),
            self.code("sin(a + a′ε) = sin a + (cos a · a′)ε", 24, g),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        rows.move_to(UP * 0.5)
        equals = rows[1][len("(a+a′ε)(b+b′ε)")]  # the "=" glyph: spaces are not glyphs
        rows[2].align_to(equals, LEFT)
        self.play(FadeIn(rows[0]))
        self.say("Take a symbol ε that isn't zero, but whose square is zero.")
        self.say("Write a number as a + a′ε: a value, and a second part riding along.")
        self.play(FadeIn(rows[1]))
        self.say("Multiply two of them. Expand, as usual.")
        tail = rows[1][-6:]  # the last term, the one with ε squared
        strike = Line(tail.get_left(), tail.get_right(), color=t.error_color, stroke_width=5)
        self.play(Create(strike))
        self.play(FadeIn(rows[2]))
        self.say("The ε² term vanishes. What's left in front of ε is a′b + ab′: the product rule.")
        self.play(FadeIn(rows[3]))
        self.say(
            "For sin, the ε part becomes cos a · a′: the chain rule. Derivatives come for free."
        )
        self.clear()

    def by_hand(self) -> None:
        """A worked example: x² + 3x at x = 2, in dual numbers."""
        n, t = self.n, self.theme
        h = n["hand"]
        rows = self.block(
            "f(x) = x² + 3x at x = 2.   Put in x = 2 + 1ε",
            f"(2 + ε)² = 4 + 4ε + ε² = {dual(*h['sq'])}",
            f"3 (2 + ε) = {dual(*h['lin'])}",
            f"sum: {dual(*h['out'])}",
            f"check: f(2) = 4 + 6 = 10,  f'(2) = 2·2 + 3 = {fmt(h['out'][1])}",
            size=23,
        ).move_to(UP * 0.4)
        rows[3].set_color(t.gradient_color)
        rows[4].set_color(t.highlight_color)
        self.play(FadeIn(rows[0]))
        self.say("Try it by hand. Feed 2 + 1ε into x² + 3x. The 1 asks: how fast, per unit of x?")
        self.play(FadeIn(rows[1:3]))
        self.say("Square it: ε² drops out, leaving 4 + 4ε. Three times it is 6 + 3ε.")
        self.play(FadeIn(rows[3]))
        self.say(f"Add: {dual(*h['out'])}. The value is f(2), and the ε part is 7.")
        self.play(FadeIn(rows[4]))
        self.say("And 7 is exactly f'(2). We never wrote down a derivative rule.")
        self.clear()

    # 2 to 4. The flow.
    def node(self, name: str, value: float, tangent: float, color: str) -> VGroup:
        """A box with a name and a dual number, value in blue and tangent in orange."""
        t = self.theme
        head = self.code(name, 20, color)
        val = self.code(fmt(value + 0.0), 22, t.forward_color)
        tan = self.code(f"+ {fmt(tangent + 0.0)}ε", 22, t.gradient_color)
        body = VGroup(val, tan).arrange(RIGHT, buff=0.15)
        inner = VGroup(head, body).arrange(DOWN, buff=0.15)
        box = RoundedRectangle(
            width=inner.width + 0.5, height=1.2, corner_radius=0.15, color=color, stroke_width=3
        )
        return VGroup(box, inner.move_to(box))

    def layout(self, values: dict[str, tuple[float, float]]) -> dict[str, VGroup]:
        """The four nodes of f in their places."""
        t = self.theme
        spots = {
            "x0": LEFT * 5.3 + UP * 1.0,
            "x1": LEFT * 5.3 + DOWN * 1.5,
            "mul": LEFT * 1.8 + DOWN * 0.3,
            "sin": LEFT * 1.8 + UP * 2.0,
        }
        names = {"x0": "x0", "x1": "x1", "mul": "x0 · x1", "sin": "sin x0"}
        nodes = {}
        for key, (v, d) in values.items():
            color = t.int_color if key.startswith("x") else t.text_color
            nodes[key] = self.node(names[key], v, d, color).move_to(spots[key])
        return nodes

    def flow(self) -> None:
        """Storyboard 2 to 4: seed e₁, pairs flow, the output is column 1 of J."""
        n, t = self.n, self.theme
        p1 = n["pass1"]
        nodes = self.layout(p1)
        links = [("x0", "mul"), ("x1", "mul"), ("x0", "sin")]
        arrows = VGroup(
            *(
                Arrow(
                    nodes[a][0].get_right(), nodes[b][0].get_left(), buff=0.1, color=t.stroke_color
                )
                for a, b in links
            )
        )
        seed = self.code("seed v = e₁ = (1, 0)", 24, t.gradient_color).move_to(
            LEFT * 5.0 + UP * 2.7
        )
        self.play(FadeIn(nodes["x0"]), FadeIn(nodes["x1"]), FadeIn(seed))
        self.say(f"Now run f(x) = (x0 · x1, sin x0) at x = {vec(X)}, in dual numbers.")
        self.say(
            "Seed the tangents with v = (1, 0): x0 gets 1ε, x1 gets 0ε. "
            "We are asking about moving x0."
        )
        self.play(Create(arrows[:2]), FadeIn(nodes["mul"]))
        mv, md = p1["mul"]
        self.say(
            f"The product: value {fmt(mv)}, tangent "
            f"{fmt(p1['x0'][1])}·{fmt(p1['x1'][0])} + "
            f"{fmt(p1['x0'][0])}·{fmt(p1['x1'][1])} = {fmt(md)}."
        )
        self.play(Create(arrows[2]), FadeIn(nodes["sin"]))
        sv, sd = p1["sin"]
        self.say(f"sin: value {fmt(sv)}, tangent cos({fmt(X[0])})·{fmt(p1['x0'][1])} = {fmt(sd)}.")
        jac = n["jac"]
        col = VGroup(
            self.code("tangents out", 22, t.gradient_color),
            self.code(vec([md, sd]), 26, t.gradient_color),
            self.code("column 1 of J", 22),
            self.code(vec(jac[:, 0]), 26),
        ).arrange(DOWN, buff=0.25)
        col.move_to(RIGHT * 2.6 + UP * 0.6)
        self.play(FadeIn(col[:2]))
        self.say("Read the tangents off the outputs. They are a Jacobian-vector product, J v.")
        self.play(FadeIn(col[2:]))
        self.mark_poster()
        self.say("With v = e₁ that is the first column of J, which jacfwd confirms.")
        p2 = n["pass2"]
        nodes2 = self.layout(p2)
        seed2 = self.code("seed v = e₂ = (0, 1)", 24, t.gradient_color).move_to(seed)
        col2 = (
            VGroup(
                self.code("tangents out", 22, t.gradient_color),
                self.code(vec([p2["mul"][1], p2["sin"][1]]), 26, t.gradient_color),
                self.code("column 2 of J", 22),
                self.code(vec(jac[:, 1]), 26),
            )
            .arrange(DOWN, buff=0.25)
            .move_to(col)
        )
        self.play(
            *(nodes[k].animate.become(nodes2[k]) for k in nodes),
            seed.animate.become(seed2),
            col.animate.become(col2),
        )
        self.say("Seed v = e₂ instead and run again. Now the tangents give column 2.")
        self.say("One forward pass per input: two inputs, two passes, the whole J.")
        self.clear()

    def any_direction(self) -> None:
        """A seed in any direction gives J v, a mix of columns."""
        n, t = self.n, self.theme
        jac = n["jac"]
        rows = self.block(
            "seed v = (1, 1): move x0 and x1 together",
            f"jvp(f, (x,), (v,))  # {vec(n['jvp_diag'])}",
            f"column 1 + column 2 = {vec(jac[:, 0])} + {vec(jac[:, 1])}",
            size=23,
        ).move_to(UP * 0.4)
        rows[1].set_color(t.gradient_color)
        self.play(FadeIn(rows[:2]))
        self.say("The seed doesn't have to be e₁ or e₂. Any direction works.")
        self.play(FadeIn(rows[2]))
        self.say("With v = (1, 1) you get column 1 plus column 2: the change if both inputs move.")
        self.say("That is a directional derivative, in one pass, without building J.")
        self.clear()

    def not_finite_difference(self) -> None:
        """Forward mode is exact, unlike a finite difference."""
        n, t = self.n, self.theme
        rows = self.block(
            f"jvp(f, (x,), (e1,))  # {vec(n['jvp_e1'])}",
            f"(f(x + h·e1) - f(x)) / h, h = {fmt(STEP)}  # {vec(n['finite'])}",
            f"difference from the exact column: {fmt(n['finite_error'])}",
            size=22,
        ).move_to(UP * 0.5)
        rows[0].set_color(t.gradient_color)
        rows[2].set_color(t.error_color)
        self.play(FadeIn(rows[0]))
        self.say("torch.func.jvp runs the same dual-number pass and returns J v.")
        self.play(FadeIn(rows[1:]))
        self.say(
            "Is this just a finite difference, as in D.01? "
            f"No. That one is off by {fmt(n['finite_error'])}."
        )
        self.say("Forward mode has no step and no subtraction. The ε part is exact.")
        self.clear()
        steps = n["steps"]
        rows = self.block(
            "finite difference of x0 · x1 in float32, exact answer 2:",
            *(f"h = {h:g}    ->  {fd:.6g}" for h, fd in steps),
            size=23,
        ).move_to(UP * 0.4)
        rows[2].set_color(t.highlight_color)
        rows[3].set_color(t.error_color)
        self.play(FadeIn(rows[:3]))
        self.say("Edge case: can a smaller h fix the finite difference? Only up to a point.")
        self.play(FadeIn(rows[3]))
        self.say(
            f"At h = 1e-7, float32 can't even hold 1 + h exactly, and the answer is "
            f"{steps[2][1]:.4g}."
        )
        self.say(
            "x0 · x1 is a straight line in x0, so a big h is fine here. A small h loses digits."
        )
        self.say("On a curve like sin, a big h is wrong too. Dual numbers have neither problem.")
        self.clear()

    # 5. Columns and rows.
    def cells(self, color: str) -> VGroup:
        """A 2 x 2 grid of empty cells."""
        squares = VGroup(
            *(Rectangle(width=1.4, height=0.9, color=color, stroke_width=2) for _ in range(4))
        )
        return squares.arrange_in_grid(rows=2, cols=2, buff=0)

    def columns_and_rows(self) -> None:
        """Storyboard 5: forward fills columns, reverse fills rows."""
        n, t = self.n, self.theme
        jac = n["jac"].tolist()
        fwd, rev = self.cells(t.stroke_color), self.cells(t.stroke_color)
        VGroup(fwd, rev).arrange(RIGHT, buff=3.6).move_to(UP * 0.4)
        heads = VGroup(
            self.words("forward: a column per pass", 24, t.gradient_color).next_to(
                fwd, UP, buff=0.3
            ),
            self.words("reverse: a row per pass", 24, t.highlight_color).next_to(rev, UP, buff=0.3),
        )
        self.play(Create(fwd), Create(rev), FadeIn(heads))
        self.say("Lay out the 2 by 2 Jacobian twice.")
        for c in range(2):
            entries = VGroup(
                *(
                    self.code(fmt(jac[r][c] + 0.0), 22, t.gradient_color).move_to(fwd[2 * r + c])
                    for r in range(2)
                )
            )
            self.play(
                FadeIn(entries),
                *(fwd[2 * r + c].animate.set_fill(t.gradient_color, 0.2) for r in range(2)),
            )
        self.say("Forward mode, one pass per input, fills it column by column.")
        for r in range(2):
            entries = VGroup(
                *(
                    self.code(fmt(jac[r][c] + 0.0), 22, t.highlight_color).move_to(rev[2 * r + c])
                    for c in range(2)
                )
            )
            self.play(
                FadeIn(entries),
                *(rev[2 * r + c].animate.set_fill(t.highlight_color, 0.2) for c in range(2)),
            )
        self.say(
            f"Reverse mode, one pass per output, fills it row by row. Same J: {n['jac_rev_same']}."
        )
        self.clear()

    # 6. Rule of thumb.
    def rule_of_thumb(self) -> None:
        """Storyboard 6: n inputs against m outputs."""
        n, t = self.n, self.theme
        rows = self.block(
            "n inputs, m outputs:",
            "forward mode: n passes      reverse mode: m passes",
            "",
            f"g(t) = sin(t · k), k = 1 … {WAVES}      # 1 input, {WAVES} outputs",
            f"jvp(g, (t,), (1.,))[1].shape  # torch.Size([{n['wave_shape'][0]}])",
            f"equals jacrev(g)(t)  # {n['wave_same']}",
            size=22,
        )
        rows.remove(rows[2])
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to(UP * 0.5)
        rows[3].set_color(t.gradient_color)
        self.play(FadeIn(rows[:2]))
        self.say(
            "The rule of thumb. Forward mode costs one pass per input; reverse, one per output."
        )
        self.say("A loss has one output and millions of inputs, so training uses reverse mode.")
        self.play(FadeIn(rows[2:]))
        self.say(f"But a map from one number to {WAVES} gets its whole Jacobian from a single jvp.")
        wrong = VGroup(
            self.code("make_dual(x, torch.tensor([1., 0., 0.]))", 20),
            *(
                self.code(line, 18, t.error_color)
                for line in textwrap.wrap(f"RuntimeError: {n['wrong']}", 60)
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        wrong.next_to(rows, DOWN, buff=0.5).align_to(rows, LEFT)
        self.play(FadeIn(wrong))
        self.say(
            "One rule to keep: the tangent must have the same shape as x. "
            "PyTorch refuses otherwise."
        )
        self.clear()

    def temperature(self) -> None:
        """A deep-learning use: how a softmax moves with its temperature."""
        n, t = self.n, self.theme
        probs = ", ".join(fmt(v, 3) for v in n["probs"])
        dprobs = ", ".join(fmt(v, 3) for v in n["dprobs"])
        rows = self.block(
            f"p(T) = softmax(z / T),  z = {list(LOGITS)},  T = 1",
            f"p(1)          = [{probs}]",
            "jvp(p, (T,), (1.,))   # one input, three outputs",
            f"dp/dT         = [{dprobs}]",
            f"same as jacrev: {n['dprobs_same']}",
            size=22,
        ).move_to(UP * 0.4)
        rows[3].set_color(t.gradient_color)
        self.play(FadeIn(rows[:2]))
        self.say("One more, from deep learning. Calibration tunes a softmax's temperature T.")
        self.play(FadeIn(rows[2:4]))
        self.say("One input, T, and a probability per class: the shape forward mode likes.")
        self.say("Raising T takes probability from the top class and spreads it to the others.")
        self.play(FadeIn(rows[4]))
        self.say("One jvp gives every class at once. Reverse mode would need one pass per class.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("dual numbers a + a′ε, with ε² = 0, carry derivatives", 26),
            self.words("the ε part of f(x + εv) is exactly J v", 26),
            self.words("one forward pass: one column of J, or J v for any v", 26),
            self.words("forward: n passes; reverse: m passes", 26),
            self.words(
                "forward mode is exact: no step h, no finite difference",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Forward over reverse gives Hessian-vector products, D.13.")
        self.wait(1)
