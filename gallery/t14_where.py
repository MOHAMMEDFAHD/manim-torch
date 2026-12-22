"""T.14 Comparison, where and clamp.

Goal: a comparison like x > 0 gives a mask of True and False, one per
element. where(mask, a, b) takes a where the mask is True and b where it
is False, so two curves become one piecewise curve. clamp(x, l, u) holds x
between two rails. Their gradients follow the same pieces: 1 where a value
passed through, 0 where it was replaced or flattened.

Misunderstanding it corrects: that where only computes the branch it
picks, so it guards the gradient from the other one. Both branches are
computed. where(x > 0, sqrt(x), 0) at x = -1 has a nan in sqrt, and the
gradient comes out nan. Make the input safe before the risky function.

Steps: two curves, x and 0.1x; the mask x > 0 lighting a strip under the
axis; where tracing the composite, a leaky ReLU; masks combined with &, |
and ~, counted with sum, and Python's `and` failing on them; where with
one argument; the gradient of where worked out by hand; clamp with rails
at -1 and 1, and its gradient, 1 between the rails and 0 outside; clamp
with a rail per element, and rails the wrong way round; the
misconception; floats compared with == and isclose, which is not
symmetric; ReLU as clamp, and PPO's clipped ratio; attention masking with
masked_fill, and a row with nothing left to attend to.

Design choices: the two candidate curves are faint, the chosen curve
yellow. The mask strip is yellow where True. Gradients are orange. The nan
is vermilion.

Limits: logical_and, sign, maximum and minimum are named, not drawn.
Mask arithmetic is shown in code.

Sources: PyTorch docs for ``torch.where``, ``torch.clamp``,
``torch.isclose``, ``torch.nn.functional.leaky_relu`` and
``torch.nn.functional.relu``; Schulman et al., Proximal Policy
Optimization Algorithms (2017); Vaswani et al., Attention Is All You Need
(2017). Encyclopedia entry T.14, https://deepmanim.org/concepts/t14.

Render it with:

    manim -qm gallery/t14_where.py WhereFilm
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    DashedLine,
    FadeIn,
    FadeOut,
    Rectangle,
    Text,
    VGroup,
    VMobject,
    Write,
)

from _film import Film
from manim_torch import CodeLines, TextAxes, get_theme
from manim_torch.core.format import fmt

DT = torch.float64
SLOPE = 0.1
LOW, HIGH = -1.0, 1.0
EPS = 0.2


def t14_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.linspace(-2, 2, 5, dtype=DT)
    leaky = torch.where(x > 0, x, SLOPE * x)
    grid = torch.linspace(-2, 2, 9, dtype=DT, requires_grad=True)
    grid.clamp(LOW, HIGH).sum().backward()
    assert grid.grad is not None
    bad = torch.tensor([-1.0, 4.0], dtype=DT, requires_grad=True)
    torch.where(bad > 0, torch.sqrt(bad), torch.zeros(2, dtype=DT)).sum().backward()
    assert bad.grad is not None
    safe = torch.tensor([-1.0, 4.0], dtype=DT, requires_grad=True)
    inside = torch.where(safe > 0, safe, torch.ones(2, dtype=DT))
    torch.where(safe > 0, torch.sqrt(inside), torch.zeros(2, dtype=DT)).sum().backward()
    assert safe.grad is not None
    s = torch.tensor(0.1, dtype=DT) + torch.tensor(0.2, dtype=DT)
    one, more = torch.tensor(1.0, dtype=DT), torch.tensor(1.1, dtype=DT)
    ratio = torch.tensor([0.7, 1.0, 1.4], dtype=DT)
    inner = (x > -2) & (x < 2)
    try:
        bool((x > -2) and (x < 2))
        ambiguous = ""
    except RuntimeError as e:
        ambiguous = str(e)
    xg = x.clone().requires_grad_()
    torch.where(xg > 0, xg, SLOPE * xg).sum().backward()
    assert xg.grad is not None
    floor = torch.tensor([-1.0, -1.0, 0.0, 0.0, 0.0], dtype=DT)
    scores = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]], dtype=DT)
    allowed = torch.tensor([[True, True, False], [False, False, False]])
    attn = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
    return {
        "inner": inner.tolist(),
        "inner_count": int(inner.sum()),
        "inner_fraction": inner.to(DT).mean().item(),
        "not_positive": (~(x > 0)).tolist(),
        "outer": ((x < -1) | (x > 1)).tolist(),
        "any": bool((x > 0).any()),
        "all": bool((x > 0).all()),
        "ambiguous": ambiguous,
        "where_one": torch.where(x > 0)[0].tolist(),
        "where_grad": xg.grad,
        "rails_crossed": x.clamp(min=HIGH, max=LOW),
        "floor": floor,
        "per_element": x.clamp(min=floor, max=torch.full_like(x, HIGH)),
        # A list, not a tensor: the second row is nan.
        "attn": attn.tolist(),
        "x": x,
        "mask": (x > 0).tolist(),
        "leaky": leaky,
        "leaky_ok": bool(torch.allclose(leaky, F.leaky_relu(x, SLOPE))),
        "clamped": x.clamp(LOW, HIGH),
        "clamp_grid": grid.detach(),
        "clamp_grad": grid.grad,
        # Lists, not tensors: one holds nan, which a trace can't read back.
        "bad_grad": bad.grad.tolist(),
        "safe_grad": safe.grad.tolist(),
        "sum": s.item(),
        "eq": bool(s == 0.3),
        "isclose": bool(torch.isclose(s, torch.tensor(0.3, dtype=DT))),
        "close_ab": bool(torch.isclose(one, more, rtol=0.095, atol=0)),
        "close_ba": bool(torch.isclose(more, one, rtol=0.095, atol=0)),
        "mask_grad": (x > 0).requires_grad,
        "relu_ok": bool(torch.equal(x.clamp(min=0), F.relu(x))),
        "ppo": ratio.clamp(1 - EPS, 1 + EPS),
    }


class WhereFilm(Film):
    """The T.14 film: masks, where, and clamp."""

    film_id = "t14_where"
    title = "T.14  Comparison, where and clamp"

    def construct(self) -> None:
        """Play the film."""
        self.n = t14_numbers()
        self.theme = get_theme()
        self.promise()
        self.where_curves()
        self.masks()
        self.where_gradient()
        self.clamp_rails()
        self.clamp_edges()
        self.nan_gradient()
        self.comparing_floats()
        self.activations()
        self.attention()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def graph(
        self, axes: TextAxes, ys: torch.Tensor, xs: torch.Tensor, color: str, width: float = 4
    ) -> VMobject:
        """A curve through (xs, ys) on axes."""
        lo, hi = axes.y_range[0], axes.y_range[1]
        points = [
            axes.c2p(a, b) for a, b in zip(xs.tolist(), ys.tolist(), strict=True) if lo <= b <= hi
        ]
        line = VMobject(color=color, stroke_width=width).set_points_as_corners(points)
        return line.set_fill(opacity=0)

    def vec(self, v: torch.Tensor | list[float]) -> str:
        """A short tensor or list as [a, b, ...]."""
        values = v.tolist() if isinstance(v, torch.Tensor) else v
        return "[" + ", ".join(fmt(a + 0.0) for a in values) + "]"

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A comparison makes a mask. where uses it to choose.", 30),
            self.words(
                "Two curves become one, piece by piece.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("ReLU, leaky ReLU and clipping are all built from these pieces.")
        self.say("So are attention masks, which hide the tokens a model must not see.")
        self.say("And one trap: where does not stop a nan from reaching the gradient.")
        self.play(FadeOut(lines))

    # 1 to 3. where.
    def where_curves(self) -> None:
        """Storyboard 1 to 3: two curves, a mask, the composite."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        axes = TextAxes(
            (-2.5, 2.5),
            (-1.0, 2.5),
            x_labels=[-2, -1, 1, 2],
            y_labels=[1, 2],
            x_length=6.4,
            y_length=4.2,
        ).move_to(LEFT * 2.9 + UP * 0.6)
        xs = torch.linspace(-2.5, 2.5, 201, dtype=DT)
        a = self.graph(axes, xs, xs, blue, 3).set_stroke(opacity=0.45)
        b = self.graph(axes, SLOPE * xs, xs, t.text_color, 3).set_stroke(opacity=0.45)
        tags = VGroup(
            self.mono("a = x", 20, blue).next_to(axes.c2p(2.3, 2.3), LEFT, buff=0.15),
            self.mono(f"b = {fmt(SLOPE)} x", 20).next_to(
                axes.c2p(2.5, 0.25), DOWN + LEFT, buff=0.1
            ),
        )
        self.play(Create(axes))
        self.play(Create(a), Create(b), FadeIn(tags))
        self.say(f"Two candidate curves: a = x and b = {fmt(SLOPE)} x.")
        strip_y = axes.c2p(0, -1.0)[1] - 0.35
        left_end, mid, right_end = axes.c2p(-2.5, 0)[0], axes.c2p(0, 0)[0], axes.c2p(2.5, 0)[0]
        off = Rectangle(width=mid - left_end, height=0.22, stroke_width=1, color=t.muted_text_color)
        off.move_to([(left_end + mid) / 2, strip_y, 0])
        on = Rectangle(width=right_end - mid, height=0.22, stroke_width=1, color=yellow)
        on.set_fill(yellow, opacity=0.6).move_to([(mid + right_end) / 2, strip_y, 0])
        strip_tag = self.mono("x > 0", 20, yellow).next_to(on, RIGHT, buff=0.2)
        self.play(FadeIn(off), FadeIn(on), FadeIn(strip_tag))
        self.say("The mask x > 0: False on the left, True on the right. One boolean per x.")
        out = torch.where(xs > 0, xs, SLOPE * xs)
        chosen = self.graph(axes, out, xs, yellow, 6)
        code = CodeLines(
            f"torch.where(x > 0, x, {fmt(SLOPE)} * x)",
            f"# x    = {self.vec(n['x'])}",
            f"# mask = {n['mask']}",
            f"# out  = {self.vec(n['leaky'])}",
            colors={3: yellow},
            font_size=17,
        ).move_to(RIGHT * 3.6 + UP * 0.6)
        self.play(Create(chosen), FadeIn(code), run_time=2)
        self.say("where takes a where the mask is True, and b where it is False.")
        self.say("The result is one curve, built from two pieces: a leaky ReLU.")
        self.mark_poster()
        self.clear()

    def masks(self) -> None:
        """Masks combined, counted, and turned into positions."""
        n, t = self.n, self.theme
        yellow, red = t.highlight_color, t.error_color
        rows = CodeLines(
            f"x = {self.vec(n['x'])}",
            "(x > -2) & (x < 2)".ljust(22) + f"# {n['inner']}",
            "(x < -1) | (x > 1)".ljust(22) + f"# {n['outer']}",
            "~(x > 0)".ljust(22) + f"# {n['not_positive']}",
            f"mask.sum() = {n['inner_count']}, mask.double().mean() = {fmt(n['inner_fraction'])}",
            f"(x > 0).any() = {n['any']}, (x > 0).all() = {n['all']}",
            "(x > -2) and (x < 2)",
            f"# RuntimeError: {n['ambiguous']}",
            f"torch.where(x > 0)    # positions {n['where_one']}",
            colors={4: yellow, 7: red, 8: yellow},
            font_size=19,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:4]))
        self.say("Masks combine element by element: & for and, | for or, ~ for not.")
        self.say("Strictly inside -2 and 2: three Trues in the middle.")
        self.play(FadeIn(rows[4:6]))
        self.say(
            f"A True counts as 1. sum gives how many: {n['inner_count']}. "
            f"mean gives the fraction: {fmt(n['inner_fraction'])}."
        )
        self.play(FadeIn(rows[6:8]))
        self.say("Edge case: Python's and asks one tensor for one True or False. It has five.")
        self.say("So it raises an error. Use & and |, with brackets around each comparison.")
        self.play(FadeIn(rows[8]))
        self.say("With only a mask, where gives the positions of the Trues: 3 and 4.")
        self.clear()

    def where_gradient(self) -> None:
        """A worked example: the gradient through where."""
        n, t = self.n, self.theme
        orange = t.gradient_color
        rows = CodeLines(
            f"x    = {self.vec(n['x'])}",
            f"mask = {n['mask']}",
            f"y = torch.where(x > 0, x, {fmt(SLOPE)} * x);  y.sum().backward()",
            "where True:  dy/dx = d(x)/dx     = 1",
            f"where False: dy/dx = d({fmt(SLOPE)} x)/dx = {fmt(SLOPE)}",
            f"x.grad = {self.vec(n['where_grad'])}",
            colors={3: orange, 4: orange, 5: orange},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("Work out the gradient of our leaky ReLU by hand.")
        self.play(FadeIn(rows[3:5]))
        self.say("Each element takes the slope of the branch it came from.")
        self.say(f"True gives the slope of x, 1. False gives the slope of {fmt(SLOPE)} x.")
        self.play(FadeIn(rows[5]))
        self.say(
            f"So x.grad is {self.vec(n['where_grad'])}. At x = 0 the mask is False, "
            f"so the slope there is {fmt(SLOPE)}."
        )
        self.clear()

    # 4. clamp.
    def clamp_rails(self) -> None:
        """Storyboard 4: rails at -1 and 1, and the gradient below."""
        n, t = self.n, self.theme
        yellow, orange = t.highlight_color, t.gradient_color
        top = TextAxes(
            (-2.5, 2.5),
            (-2.0, 2.0),
            x_labels=[-2, -1, 1, 2],
            y_labels=[-1, 1],
            x_length=6.4,
            y_length=3.0,
        ).move_to(LEFT * 2.9 + UP * 1.2)
        low = TextAxes(
            (-2.5, 2.5), (-0.2, 1.4), x_labels=[], y_labels=[1], x_length=6.4, y_length=1.3
        ).move_to(LEFT * 2.9 + DOWN * 1.75)
        xs = torch.linspace(-2.5, 2.5, 201, dtype=DT)
        line = self.graph(top, xs, xs, t.forward_color, 3).set_stroke(opacity=0.45)
        rails = VGroup(
            *(
                DashedLine(top.c2p(-2.5, v), top.c2p(2.5, v), color=t.muted_text_color)
                for v in (LOW, HIGH)
            )
        )
        self.play(Create(top), Create(line))
        self.say("Now y = x, and two rails at -1 and 1.")
        clamped = self.graph(top, xs.clamp(LOW, HIGH), xs, yellow, 6)
        self.play(Create(rails), Create(clamped), run_time=1.5)
        self.say("clamp(x, -1, 1) holds x between the rails: outside, it is flattened onto them.")
        g = xs.clone().requires_grad_()
        g.clamp(LOW, HIGH).sum().backward()
        assert g.grad is not None
        grad = self.graph(low, g.grad, xs, orange, 5)
        name = self.mono("gradient", 20, orange).next_to(low, RIGHT, buff=0.2)
        code = VGroup(
            self.mono("x    = " + self.vec(n["clamp_grid"]), 16),
            self.mono("grad = " + self.vec(n["clamp_grad"]), 16, orange),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        code.scale_to_fit_width(min(code.width, 6.0)).move_to(RIGHT * 3.5 + DOWN * 0.2)
        vals = VGroup()
        self.play(Create(low), Create(grad), FadeIn(name), FadeIn(code), FadeIn(vals))
        self.say(
            "Its gradient: 1 between the rails, 0 outside. Flattened values pass nothing back."
        )
        self.say(
            "Exactly at -1 and 1, PyTorch still passes a gradient of 1: the rails count as inside."
        )
        self.say("ReLU is clamp with only a floor: clamp(x, min=0).")
        self.clear()

    def clamp_edges(self) -> None:
        """Clamp with a rail per element, and rails the wrong way round."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"x = {self.vec(n['x'])}",
            f"floor = {self.vec(n['floor'])};  ones = torch.ones(5)",
            f"x.clamp(min=floor, max=ones)   # {self.vec(n['per_element'])}",
            "x.clamp(min=1, max=-1)",
            f"# {self.vec(n['rails_crossed'])}   max wins",
            colors={2: t.highlight_color, 4: t.error_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("The rails can be tensors too, one floor and one ceiling per element.")
        self.say("Here the floor is -1 for the first two numbers and 0 for the rest.")
        self.play(FadeIn(rows[3:]))
        self.say("Edge case: put the rails the wrong way round, min above max.")
        self.say("PyTorch doesn't complain. Every value becomes max, -1. Check your order.")
        self.clear()

    def nan_gradient(self) -> None:
        """The misconception: where computes both branches."""
        n, t = self.n, self.theme
        red = t.error_color
        rows = CodeLines(
            "x = torch.tensor([-1.0, 4.0], requires_grad=True)",
            "y = torch.where(x > 0, torch.sqrt(x), 0)",
            f"y.sum().backward()  ->  x.grad = {self.vec(n['bad_grad'])}",
            "safe = torch.where(x > 0, x, 1.0)    # make the input safe first",
            "y = torch.where(x > 0, torch.sqrt(safe), 0)",
            f"y.sum().backward()  ->  x.grad = {self.vec(n['safe_grad'])}",
            colors={2: red, 5: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(
            "A common belief: where only runs the branch it picks, so sqrt(-1) is never touched."
        )
        self.play(FadeIn(rows[2]))
        self.say("But the gradient at x = -1 is nan.")
        self.say(
            "Both branches run for every element. sqrt(-1) is nan, and nan times 0 is still nan."
        )
        self.play(FadeIn(rows[3:]))
        self.say("The fix: make the input safe before the risky function, then choose.")
        self.clear()

    def comparing_floats(self) -> None:
        """Edge case: == on floats, and isclose is not symmetric."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"0.1 + 0.2 = {n['sum']!r}      (float64)",
            f"(0.1 + 0.2) == 0.3          # {n['eq']}",
            f"torch.isclose(0.1 + 0.2, 0.3) # {n['isclose']}",
            "# isclose(a, b): |a - b| <= atol + rtol * |b|",
            f"isclose(1.0, 1.1, rtol=0.095, atol=0)   # {n['close_ab']}",
            f"isclose(1.1, 1.0, rtol=0.095, atol=0)   # {n['close_ba']}",
            f"(x > 0).requires_grad      # {n['mask_grad']}",
            colors={1: t.error_color, 2: t.highlight_color, 5: t.error_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("Edge case: floats rarely land exactly. 0.1 + 0.2 is not 0.3, so == says False.")
        self.play(FadeIn(rows[3:6]))
        self.say(
            "isclose allows a tolerance. It scales with the second argument, so order matters."
        )
        self.say(
            "isclose(1.0, 1.1): the tolerance is 0.095 x 1.1 = 0.1045, and the gap of 0.1 fits."
        )
        self.say("Swap them: 0.095 x 1.0 = 0.095, and the same gap no longer fits.")
        self.play(FadeIn(rows[6]))
        self.say("And a mask is booleans: no gradient flows through a comparison.")
        self.clear()

    def activations(self) -> None:
        """A deep-learning use: activations and PPO clipping."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.where(x > 0, x, 0.1 * x) == F.leaky_relu(x, 0.1)   # {n['leaky_ok']}",
            f"x.clamp(min=0) == F.relu(x)                              # {n['relu_ok']}",
            "# PPO: keep the policy ratio near 1",
            f"ratio.clamp(1 - {fmt(EPS)}, 1 + {fmt(EPS)})  # [0.7, 1, 1.4] -> {self.vec(n['ppo'])}",
            colors={0: t.highlight_color, 1: t.highlight_color, 3: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("In deep learning: leaky ReLU is exactly our where, and ReLU is a clamp.")
        self.play(FadeIn(rows[2:]))
        self.say("PPO clamps how far a new policy may move from the old one in one update.")
        self.say("A ratio of 1.4 is cut to 1.2. A ratio of 0.7 is raised to 0.8.")
        self.say("Outside the rails the gradient is 0, so the update stops pushing.")
        self.clear()

    def attention(self) -> None:
        """A second deep-learning use: attention masking."""
        n, t = self.n, self.theme
        good, bad = n["attn"]
        rows = CodeLines(
            "scores = [[1, 2, 3], [0.5, 0.5, 0.5]]",
            "allowed = [[True, True, False], [False, False, False]]",
            "p = scores.masked_fill(~allowed, -inf).softmax(-1)",
            f"p[0] = {self.vec([round(v, 3) for v in good])}",
            f"p[1] = {self.vec(bad)}",
            colors={3: t.highlight_color, 4: t.error_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("One more: attention hides tokens with a mask before the softmax.")
        self.say("masked_fill writes minus infinity where the mask says no. It is a where.")
        self.play(FadeIn(rows[3]))
        self.say("exp of minus infinity is 0, so the hidden token gets probability 0.")
        self.say(
            "The first row shares its attention between the two allowed tokens: 0.27 and 0.73."
        )
        self.play(FadeIn(rows[4]))
        self.say("Edge case: a row with nothing allowed is all minus infinity. softmax gives nan.")
        self.say("Make sure every row can see at least one token, often itself.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("x > 0 gives a mask of booleans, with no gradient", 26),
            self.words("combine masks with &, | and ~, never with and / or", 26),
            self.words("where(mask, a, b): a where True, b where False", 26),
            self.words("clamp(x, l, u): flat outside the rails, gradient 0 there", 26),
            self.words("compare floats with isclose; order of arguments matters", 26),
            self.words(
                "where computes both branches: make inputs safe first",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Choose with a mask, hold with rails, and watch both branches.")
        self.wait(1)
