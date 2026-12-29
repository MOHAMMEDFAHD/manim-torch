"""D.07 The multivariate chain rule.

Goal: the derivative of a chain of functions is the product of their
derivatives. For y = exp(sin(x²)) that is three numbers multiplied; for maps
between vectors it is a product of Jacobians, J = J₃ J₂ J₁, with the last
function's Jacobian on the left. Matrix products can be grouped either way
and give the same answer, but not the same cost. Where a variable reaches
the output along two paths, the two products add.

Misunderstanding it corrects: that the grouping is only a matter of taste.
For a scalar output, starting from the output side keeps every product a row
vector times a matrix; starting from the input side multiplies full matrices.
With three 1000-wide layers that is 4 million flops against 2 billion, the
reason training uses reverse mode.

Steps: y = exp(sin(x²)) at x = 0.5, its three local derivatives appearing
one at a time and their product matching x.grad; three Jacobian blocks,
1 x 3, 3 x 4 and 4 x 5, from a small real network, and their product
matching jacrev of the whole chain; grouping from the left, two cheap
products, 64 flops; from the right, a matrix-matrix product first,
150 flops; the same at width 1000; the Jacobian of one tanh layer worked
out by hand, and backward computing v J without ever building J; a diamond,
x² and sin x multiplied, whose two paths add up to x.grad; detach cutting
one path, and x · x · x as three paths; ten layers with and without a
residual connection, whose extra path keeps the gradient alive.

Design choices: each block is drawn with its true shape, one square per
entry, so the size of a product is visible before it is computed. Flop
counts come from torch.utils.flop_counter.FlopCounterMode, not from a
formula.

Sources: PyTorch docs for ``Tensor.backward``, ``torch.func.jacrev`` and
``torch.utils.flop_counter.FlopCounterMode``; the autograd mechanics notes;
He et al., Deep Residual Learning for Image Recognition (2016). Encyclopedia
entry D.07, https://deepmanim.org/concepts/d07.

Render it with:

    manim -qm gallery/d07_chain_rule.py ChainRuleFilm
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    Rectangle,
    RoundedRectangle,
    Text,
    VGroup,
    Write,
)
from torch.func import jacrev
from torch.utils.flop_counter import FlopCounterMode

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

X0 = 0.5
SEED = 0
WIDTHS = (5, 4, 3, 1)  # x has 5 numbers, then 4, then 3, then the output
WIDE = 1000
DIAMOND_X = 1.0
UNIT = 0.42  # screen size of one Jacobian entry
SMALL_A = [[1.0, 2.0], [0.0, 1.0]]
SMALL_V = [0.5, -0.5]
DEPTH, SCALE = 10, 0.1


def flops(fn: Any) -> tuple[Any, int]:
    """Run fn and return its result and the flops PyTorch counted."""
    with FlopCounterMode(display=False) as counter:
        out = fn()
    return out, int(counter.get_total_flops())


def d07_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X0, requires_grad=True)
    y = torch.exp(torch.sin(x**2))
    y.backward()
    assert x.grad is not None
    t = torch.tensor(X0)
    factors = [(2 * t).item(), torch.cos(t**2).item(), torch.exp(torch.sin(t**2)).item()]

    torch.manual_seed(SEED)
    a = torch.randn(WIDTHS[1], WIDTHS[0])
    b = torch.randn(WIDTHS[2], WIDTHS[1])
    w = torch.randn(WIDTHS[2])

    def f1(v: torch.Tensor) -> torch.Tensor:
        return torch.tanh(a @ v)

    def f2(h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(b @ h)

    def f3(h: torch.Tensor) -> torch.Tensor:
        return (w @ h).reshape(1)

    x0 = torch.randn(WIDTHS[0])
    h1, h2 = f1(x0), f2(f1(x0))
    j1, j2, j3 = jacrev(f1)(x0), jacrev(f2)(h1), jacrev(f3)(h2)
    whole = jacrev(lambda v: f3(f2(f1(v))))(x0)
    left, left_flops = flops(lambda: (j3 @ j2) @ j1)
    right, right_flops = flops(lambda: j3 @ (j2 @ j1))
    _, step_l1 = flops(lambda: j3 @ j2)
    _, step_r1 = flops(lambda: j2 @ j1)

    row, m1, m2 = torch.randn(1, WIDE), torch.randn(WIDE, WIDE), torch.randn(WIDE, WIDE)
    _, wide_left = flops(lambda: (row @ m1) @ m2)
    _, wide_right = flops(lambda: row @ (m1 @ m2))

    xd = torch.tensor(DIAMOND_X, requires_grad=True)
    sq, sn = xd**2, torch.sin(xd)
    (sq * sn).backward()
    assert xd.grad is not None
    td = torch.tensor(DIAMOND_X)
    via_square = (torch.sin(td) * 2 * td).item()
    via_sin = (td**2 * torch.cos(td)).item()
    dt = torch.float64
    sa, sv = torch.tensor(SMALL_A, dtype=dt), torch.tensor(SMALL_V, dtype=dt)
    z = sa @ sv
    slope = 1 - torch.tanh(z) ** 2
    by_hand = torch.diag(slope) @ sa
    layer = jacrev(lambda u: torch.tanh(sa @ u))(sv)
    ones = torch.ones(2, dtype=dt)
    u = sv.clone().requires_grad_()
    torch.tanh(sa @ u).backward(ones)
    assert u.grad is not None

    xc = torch.tensor(DIAMOND_X, dtype=dt, requires_grad=True)
    (xc**2 * torch.sin(xc).detach()).backward()
    assert xc.grad is not None
    xt = torch.tensor(2.0, dtype=dt, requires_grad=True)
    (xt * xt * xt).backward()
    assert xt.grad is not None

    deep = {}
    for residual in (False, True):
        xr = torch.tensor(1.0, dtype=dt, requires_grad=True)
        h = xr
        for _ in range(DEPTH):
            h = h + SCALE * h if residual else SCALE * h
        h.backward()
        assert xr.grad is not None
        deep[residual] = xr.grad.item()
    return {
        "z": z.tolist(),
        "slope": slope.tolist(),
        "by_hand": by_hand.tolist(),
        "layer_matches": bool(torch.allclose(layer, by_hand)),
        "vjp": u.grad.tolist(),
        "vjp_matches": bool(torch.allclose(u.grad, ones @ by_hand)),
        "cut_grad": xc.grad.item(),
        "cubed_grad": xt.grad.item(),
        "plain_deep": deep[False],
        "residual_deep": deep[True],
        "factors": factors,
        "product": math.prod(factors),
        "autograd": x.grad.item(),
        "shapes": [tuple(j.shape) for j in (j3, j2, j1)],
        "whole_shape": tuple(whole.shape),
        "chain_matches": bool(torch.allclose(whole, j3 @ j2 @ j1, atol=1e-6)),
        "same_answer": bool(torch.allclose(left, right, atol=1e-6)),
        "left_flops": left_flops,
        "right_flops": right_flops,
        "left_steps": (step_l1, left_flops - step_l1),
        "right_steps": (step_r1, right_flops - step_r1),
        "wide_left": wide_left,
        "wide_right": wide_right,
        "diamond": {
            "square": (td**2).item(),
            "sin": torch.sin(td).item(),
            "d_square": (2 * td).item(),
            "d_sin": torch.cos(td).item(),
            "via_square": via_square,
            "via_sin": via_sin,
            "grad": xd.grad.item(),
        },
    }


class ChainRuleFilm(Film):
    """The D.07 film: derivatives multiply along a chain and add across paths."""

    film_id = "d07_chain_rule"
    title = "D.07  The multivariate chain rule"

    def construct(self) -> None:
        """Play the film."""
        self.n = d07_numbers()
        self.theme = get_theme()
        self.promise()
        self.scalar_chain()
        self.blocks()
        self.groupings()
        self.wide()
        self.layer_by_hand()
        self.vjp()
        self.diamond()
        self.cut_paths()
        self.residual()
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
            self.words("Along a chain, derivatives multiply.", 30),
            self.words("Across branches, they add.", 30, self.theme.highlight_color),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("One rule, three pictures: numbers, matrices, and a graph with two paths.")
        self.say("It is the whole of backward(). Every gradient PyTorch computes comes from it.")
        self.say("We will also see why the order of the products matters so much.")
        self.play(FadeOut(lines))

    # 1. Numbers.
    def box(self, text: str, color: str) -> VGroup:
        """A labelled box for one function in a chain."""
        label = self.code(text, 22, color)
        width = max(1.7, label.width + 0.45)
        rect = RoundedRectangle(
            width=width, height=0.8, corner_radius=0.15, color=color, stroke_width=3
        )
        return VGroup(rect, label.move_to(rect))

    def scalar_chain(self) -> None:
        """Storyboard 1: y = exp(sin(x²)), one factor at a time."""
        n, t = self.n, self.theme
        g = t.gradient_color
        names = [f"x = {fmt(X0)}", "square", "sin", "exp"]
        boxes = VGroup(
            *(self.box(s, t.forward_color if k else t.int_color) for k, s in enumerate(names))
        )
        boxes.arrange(RIGHT, buff=1.0).move_to(UP * 1.4)
        arrows = VGroup(
            *(
                Arrow(a.get_right(), b.get_left(), buff=0.1, color=t.stroke_color)
                for a, b in pairwise(boxes)
            )
        )
        local = ("2x", "cos(x²)", "exp(sin(x²))")
        factors = n["factors"]
        tags = VGroup(
            *(
                self.code(f"{name} = {fmt(v)}", 20, g).next_to(box, DOWN, buff=0.3 + 0.45 * (k % 2))
                for k, (name, v, box) in enumerate(zip(local, factors, boxes[1:], strict=True))
            )
        )
        self.play(FadeIn(boxes), Create(arrows))
        self.say(f"Start with numbers: y = exp(sin(x²)) at x = {fmt(X0)}, a chain of three steps.")
        for k in range(3):
            self.play(FadeIn(tags[k]))
            if k == 0:
                self.say(f"Nudge x. Squaring stretches the nudge by 2x = {fmt(factors[0])}.")
            elif k == 1:
                self.say(f"sin stretches what arrives by cos(x²) = {fmt(factors[1])}.")
            else:
                self.say(f"exp stretches it again, by {fmt(factors[2])}.")
        result = (
            VGroup(
                self.code(
                    " × ".join(fmt(v) for v in factors) + f" = {fmt(n['product'])}",
                    26,
                    g,
                ),
                self.code(f"x.grad  # {fmt(n['autograd'])}", 24, g),
            )
            .arrange(DOWN, buff=0.3)
            .move_to(DOWN * 1.2)
        )
        self.play(FadeIn(result[0]))
        self.say("The stretches multiply. That product is dy/dx.")
        self.play(FadeIn(result[1]))
        self.say("y.backward() gives the same number. Every local derivative was used once.")
        self.clear()

    # 2. Matrices.
    def grid_block(self, rows: int, cols: int, color: str) -> VGroup:
        """A Jacobian drawn as rows x cols squares."""
        cells = VGroup(
            *(
                Rectangle(
                    width=UNIT,
                    height=UNIT,
                    stroke_width=1.2,
                    stroke_color=color,
                    fill_color=color,
                    fill_opacity=0.25,
                )
                for _ in range(rows * cols)
            )
        )
        return cells.arrange_in_grid(rows=rows, cols=cols, buff=0)

    def blocks(self) -> None:
        """Storyboard 2: three Jacobian blocks of chained shapes."""
        n, t = self.n, self.theme
        colors = (t.highlight_color, t.int_color, t.forward_color)
        self.mats = VGroup(
            *(self.grid_block(r, c, col) for (r, c), col in zip(n["shapes"], colors, strict=True))
        )
        self.mats.arrange(RIGHT, buff=0.6, aligned_edge=UP).move_to(UP * 0.8)
        self.labels = VGroup(
            *(
                self.code(f"J{3 - k} {r}×{c}", 20, colors[k]).next_to(m, DOWN, buff=0.25)
                for k, (m, (r, c)) in enumerate(zip(self.mats, n["shapes"], strict=True))
            )
        )
        self.play(FadeIn(self.mats, lag_ratio=0.3), FadeIn(self.labels))
        self.say(
            f"Now vectors. A small network takes {WIDTHS[0]} numbers to {WIDTHS[1]}, then to "
            f"{WIDTHS[2]}, then to one."
        )
        self.say("Each step has a Jacobian. The last step's is on the left: J = J3 J2 J1.")
        self.say(
            "Each block is drawn entry by entry. "
            "Neighbouring sizes match, so they can be multiplied."
        )
        check = self.code(
            f"jacrev(whole chain) == J3 @ J2 @ J1  # {n['chain_matches']}", 20
        ).move_to(DOWN * 1.6)
        self.play(FadeIn(check))
        self.say(
            f"PyTorch's Jacobian of the whole chain, {n['whole_shape'][0]} by "
            f"{n['whole_shape'][1]}, equals that product."
        )
        self.play(FadeOut(check))

    def groupings(self) -> None:
        """Storyboard 3 and 4: the same product grouped two ways."""
        n, t = self.n, self.theme
        (r3, _), (r2, c2), (_, c1) = n["shapes"]
        l1, l2 = n["left_steps"]
        q1, q2 = n["right_steps"]
        start = VGroup(self.mats.copy(), self.labels.copy())

        def merge(
            parts: VGroup, rows: int, cols: int, color: str, counter: Text, text: str
        ) -> VGroup:
            new = self.grid_block(rows, cols, color).move_to(parts, aligned_edge=UP)
            self.play(FadeOut(parts), FadeIn(new), counter.animate.become(
                self.code(text, 26, color).move_to(counter)
            ))  # fmt: skip
            return new

        counter = self.code("flops: 0", 26, t.highlight_color).move_to(DOWN * 2.1)
        j3, j2, j1 = self.mats
        self.play(FadeIn(counter))
        self.say("Group from the left first: J3 times J2.")
        row = merge(
            VGroup(j3, j2, self.labels[0], self.labels[1]),
            r3,
            c2,
            t.gradient_color,
            counter,
            f"flops: {l1}",
        )
        self.say(f"A row times a matrix: still one row. {l1} flops.")
        done = merge(
            VGroup(row, j1, self.labels[2]),
            r3,
            c1,
            t.gradient_color,
            counter,
            f"flops: {l1} + {l2} = {n['left_flops']}",
        )
        self.say(f"Then that row times J1: {n['left_flops']} flops in all.")
        self.say("Every middle result was a single row.")
        self.play(FadeOut(done), FadeOut(counter))

        mats, labels = start
        j3, j2, j1 = mats
        self.play(FadeIn(start))
        counter = self.code("flops: 0", 26, t.error_color).move_to(DOWN * 2.1)
        self.play(FadeIn(counter))
        self.say("Now from the right: J2 times J1 first.")
        block = merge(
            VGroup(j2, j1, labels[1], labels[2]), r2, c1, t.error_color, counter, f"flops: {q1}"
        )
        self.say(f"That is a whole matrix times a matrix: a {r2} by {c1} result, {q1} flops.")
        merge(
            VGroup(j3, labels[0], block),
            r3,
            c1,
            t.error_color,
            counter,
            f"flops: {q1} + {q2} = {n['right_flops']}",
        )
        self.say(
            f"Same answer, allclose {n['same_answer']}, but {n['right_flops']} flops against "
            f"{n['left_flops']}."
        )
        self.clear()

    def wide(self) -> None:
        """The same two groupings at width 1000."""
        n, t = self.n, self.theme
        rows = self.block(
            f"row: 1×{WIDE},  two Jacobians {WIDE}×{WIDE}",
            f"(row @ J2) @ J1   # {n['wide_left']:,} flops",
            f"row @ (J2 @ J1)   # {n['wide_right']:,} flops",
            size=24,
        ).move_to(UP * 0.5)
        rows[1].set_color(t.highlight_color)
        rows[2].set_color(t.error_color)
        self.play(FadeIn(rows[0]))
        self.say(f"With layers {WIDE} wide, the gap is no longer small.")
        self.play(FadeIn(rows[1:]))
        ratio = round(n["wide_right"] / n["wide_left"])
        self.say(f"Starting from the output side costs about {ratio} times less.")
        self.say("A loss is one number, so starting from it keeps every step a single row.")
        self.say("That is reverse mode, D.08.")
        self.play(FadeOut(rows))

    def layer_by_hand(self) -> None:
        """A worked example: the Jacobian of one tanh layer."""
        n, t = self.n, self.theme
        g, yellow = t.gradient_color, t.highlight_color
        s0 = fmt(n["slope"][0], 4)
        row0 = ", ".join(fmt(v + 0.0, 4) for v in n["by_hand"][0])
        row1 = ", ".join(fmt(v + 0.0, 4) for v in n["by_hand"][1])
        rows = self.block(
            "f(v) = tanh(A v),   A = [[1, 2], [0, 1]],   v = [0.5, -0.5]",
            "chain: J = diag(1 - tanh²(A v)) · A",
            f"A v = {[fmt(v) for v in n['z']]}".replace("'", ""),
            f"1 - tanh²(-0.5) = {s0}   for both rows",
            f"J = [[{row0}], [{row1}]]",
            f"jacrev(f)(v) matches: {n['layer_matches']}",
            size=21,
        ).move_to(UP * 0.4)
        rows[1].set_color(yellow)
        rows[4].set_color(g)
        self.play(FadeIn(rows[:2]))
        self.say("Where do those blocks come from? Work one out by hand: a tanh layer.")
        self.say("It is a chain of two steps, A times v, then tanh. So its Jacobian is a product.")
        self.play(FadeIn(rows[2:4]))
        self.say(f"Both entries of A v are -0.5, and tanh's slope there is {s0}.")
        self.play(FadeIn(rows[4:]))
        self.say("Each row of A is scaled by its slope. PyTorch's jacrev agrees.")
        self.say("The 0 in A stays 0 in J: the first input can't move the second output.")
        self.clear()

    def vjp(self) -> None:
        """Backward computes v J without building J."""
        n, t = self.n, self.theme
        vjp = ", ".join(fmt(v, 4) for v in n["vjp"])
        rows = self.block(
            "y = tanh(A u);   y.backward(gradient=[1, 1])",
            f"u.grad = [{vjp}]",
            f"[1, 1] @ J = the same: {n['vjp_matches']}",
            size=22,
        ).move_to(UP * 0.4)
        rows[1].set_color(t.gradient_color)
        self.play(FadeIn(rows[0]))
        self.say("backward never builds a Jacobian. It is handed a row, and multiplies it through.")
        self.play(FadeIn(rows[1:]))
        self.say("Hand it [1, 1], and u.grad is that row times J: the vector-Jacobian product.")
        self.say("That is the cheap left-to-right grouping, done one step at a time.")
        self.say("A model with a million weights would need a million-column J. backward skips it.")
        self.clear()

    # 5. Two paths.
    def diamond(self) -> None:
        """Storyboard 5: x reaches y along two paths; they add."""
        n, t = self.n, self.theme
        d = n["diamond"]
        g = t.gradient_color
        spots = {
            "x": LEFT * 5.9,
            "sq": LEFT * 3.3 + UP * 1.5,
            "sin": LEFT * 3.3 + DOWN * 1.5,
            "y": LEFT * 0.5,
        }
        nodes = {
            "x": self.box(f"x = {fmt(DIAMOND_X)}", t.int_color),
            "sq": self.box(f"x² = {fmt(d['square'])}", t.forward_color),
            "sin": self.box(f"sin x = {fmt(d['sin'])}", t.forward_color),
            "y": self.box("y = x² · sin x", t.forward_color),
        }
        for key, mob in nodes.items():
            mob.move_to(spots[key] + DOWN * 0.2)
        edges = {
            ("x", "sq"): f"2x = {fmt(d['d_square'])}",
            ("x", "sin"): f"cos x = {fmt(d['d_sin'])}",
            ("sq", "y"): f"sin x = {fmt(d['sin'])}",
            ("sin", "y"): f"x² = {fmt(d['square'])}",
        }
        sides = {
            ("x", "sq"): UP + LEFT,
            ("x", "sin"): DOWN + LEFT,
            ("sq", "y"): UP + RIGHT,
            ("sin", "y"): DOWN + RIGHT,
        }
        arrows, tags = VGroup(), VGroup()
        for (a, b), text in edges.items():
            arrow = Arrow(
                nodes[a][0].get_center(), nodes[b][0].get_center(), buff=0.0, color=t.stroke_color
            )
            arrow.put_start_and_end_on(
                nodes[a][0].get_boundary_point(arrow.get_unit_vector()),
                nodes[b][0].get_boundary_point(-arrow.get_unit_vector()),
            )
            arrows.add(arrow)
            tags.add(self.code(text, 17, g).next_to(arrow.get_center(), sides[(a, b)], buff=0.08))
        self.play(*(FadeIn(m) for m in nodes.values()), Create(arrows))
        self.say("Last, a diamond: y = x² · sin x. x reaches y along two paths.")
        self.play(FadeIn(tags))
        self.say("Each edge carries its local derivative.")
        sums = VGroup(
            self.code(
                f"top path:    {fmt(d['d_square'])} × {fmt(d['sin'])} = {fmt(d['via_square'])}",
                20,
                g,
            ),
            self.code(
                f"bottom path: {fmt(d['d_sin'])} × {fmt(d['square'])} = {fmt(d['via_sin'])}", 20, g
            ),
            self.code(
                f"sum: {fmt(d['via_square'] + d['via_sin'])}    x.grad  # {fmt(d['grad'])}",
                22,
                t.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        sums.move_to(UP * 0.2).align_to(RIGHT * 1.3, LEFT)
        self.play(FadeIn(sums[0]))
        self.say("Along each path, multiply.")
        self.play(FadeIn(sums[1]))
        self.play(FadeIn(sums[2]))
        self.say(f"Across paths, add: {fmt(d['grad'])}, exactly what autograd puts in x.grad.")
        self.mark_poster()
        self.clear()

    def cut_paths(self) -> None:
        """Edge cases: detach cuts a path; x · x · x is three paths."""
        n, t = self.n, self.theme
        d = n["diamond"]
        rows = self.block(
            f"y = x**2 * torch.sin(x)            # x.grad = {fmt(d['grad'])}",
            f"y = x**2 * torch.sin(x).detach()   # x.grad = {fmt(n['cut_grad'])}",
            f"y = x * x * x,  x = 2              # x.grad = {fmt(n['cubed_grad'])} = 3x²",
            size=21,
        ).move_to(UP * 0.4)
        rows[1].set_color(t.error_color)
        rows[2].set_color(t.highlight_color)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: detach the sin branch, and autograd forgets that path.")
        self.say(
            f"Only the top path is left: {fmt(n['cut_grad'])}. No error, just a smaller gradient."
        )
        self.play(FadeIn(rows[2]))
        self.say("Using x three times makes three paths. Each gives x², and they add to 3x², 12.")
        self.say("Cutting a path is sometimes what you want: a target that must not be trained.")
        self.clear()

    def residual(self) -> None:
        """A second deep-learning use: a residual connection adds a path."""
        n, t = self.n, self.theme
        rows = self.block(
            f"{DEPTH} layers, each h = {fmt(SCALE)} * h",
            f"x.grad = {fmt(SCALE)}^{DEPTH} = {fmt(n['plain_deep'], 2)}",
            f"{DEPTH} layers, each h = h + {fmt(SCALE)} * h      # a residual connection",
            f"x.grad = (1 + {fmt(SCALE)})^{DEPTH} = {fmt(n['residual_deep'], 4)}",
            size=22,
        ).move_to(UP * 0.4)
        rows[1].set_color(t.error_color)
        rows[3].set_color(t.highlight_color)
        self.play(FadeIn(rows[:2]))
        self.say("One more, from deep learning. Stack ten layers that each scale by 0.1.")
        self.say("Ten local derivatives of 0.1 multiply to 1e-10. The gradient has vanished.")
        self.play(FadeIn(rows[2:]))
        self.say("A residual connection adds h back. Each layer now has two paths: 1 and 0.1.")
        self.say(
            f"They add to 1.1 per layer, and 1.1 to the tenth is {fmt(n['residual_deep'], 4)}. "
            "The gradient survives."
        )
        self.say("ResNets and transformers add their input back at every block for this reason.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("along a chain, local derivatives multiply", 26),
            self.words("for vectors: J = J3 J2 J1, last step on the left", 26),
            self.words("where paths branch and rejoin, their products add", 26),
            self.words("detach removes a path; a residual connection adds one", 26),
            self.words("any grouping gives the same answer", 26),
            self.words(
                "but from the output side it costs far less", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("backward() is this rule, applied from the loss back to every parameter.")
        self.wait(1)
