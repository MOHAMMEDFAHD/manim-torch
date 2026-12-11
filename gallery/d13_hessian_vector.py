"""D.13 Higher-order derivatives and Hessian-vector products.

Goal: a gradient is itself a function you can differentiate. With
create_graph=True, backward records its own work as a new graph, so a
second backward can run through it: f(x) = x³ gives 3x², then 6x, then 6.
For a vector input this gives the Hessian-vector product
Hv = ∇(∇f · v): how the gradient arrow changes when the point moves along
v. It costs about two gradients and needs memory for one vector, never the
n x n Hessian.

Misunderstanding it corrects: that using curvature means building the full
Hessian. For a model with a billion parameters the Hessian alone would need
4 exabytes in float32; Hv needs 4 gigabytes, the size of one gradient.

Steps: f = x³ at x = 2, its forward graph, the backward graph recorded as
new nodes, and the second sweep through them; the same call without
create_graph failing; f(x, y) = x²y + y³ at (1, 1), its gradient arrow
moving as the point slides along v = (1, 0), and the difference quotient
approaching Hv = (2, 2); Hv computed three ways; the n² against n table;
the WGAN-GP gradient penalty, which trains through a gradient.

Design choices: forward nodes are blue, the recorded backward nodes orange,
and the second sweep yellow. In the plane, gradient arrows are drawn at a
quarter of their length so they fit; the Hv readouts are full size.

Sources: PyTorch docs for ``torch.autograd.grad`` (``create_graph``),
``torch.autograd.functional.hvp``, ``torch.func.jvp``, ``torch.func.grad``
and ``torch.func.hessian``; Gulrajani et al., "Improved Training of
Wasserstein GANs" (2017) for the gradient penalty. Encyclopedia entry D.13.

Render it with:

    manim -qm gallery/d13_hessian_vector.py HessianVectorFilm
"""

from __future__ import annotations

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
    Dot,
    FadeIn,
    FadeOut,
    NumberPlane,
    RoundedRectangle,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
)
from torch.func import grad, hessian, jvp

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

X0 = 2.0
POINT, V = [1.0, 1.0], [1.0, 0.0]
STEPS = [0.5, 0.1, 0.01]
SIZES = [10**3, 10**6, 10**9]
ARROW = 0.25  # gradient arrows are drawn at this fraction of their length
SEED = 0


def surface(p: torch.Tensor) -> torch.Tensor:
    """f(x, y) = x²y + y³."""
    return p[0] ** 2 * p[1] + p[1] ** 3


def readable(n_bytes: float) -> str:
    """A byte count with a unit, like 4 GB."""
    for unit in ("B", "KB", "MB", "GB", "TB", "PB", "EB"):
        if n_bytes < 1000:
            return f"{fmt(n_bytes)} {unit}"
        n_bytes /= 1000
    return f"{fmt(n_bytes)} ZB"


def d13_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X0, requires_grad=True)
    f = x**3
    (g,) = torch.autograd.grad(f, x, create_graph=True)
    (h,) = torch.autograd.grad(g, x, create_graph=True)
    (t,) = torch.autograd.grad(h, x)
    plain = torch.tensor(X0, requires_grad=True)
    (g_plain,) = torch.autograd.grad(plain**3, plain)
    try:
        torch.autograd.grad(g_plain, plain)
        refused = ""
    except RuntimeError as e:
        refused = str(e)

    p, v = torch.tensor(POINT), torch.tensor(V)
    gradient = grad(surface)
    hv_forward = jvp(gradient, (p,), (v,))[1]
    q = p.clone().requires_grad_()
    (gq,) = torch.autograd.grad(surface(q), q, create_graph=True)
    (hv_reverse,) = torch.autograd.grad(gq @ v, q)
    hv_functional = torch.autograd.functional.hvp(surface, p, v)[1]
    pd, vd = p.double(), v.double()
    quotients = [((gradient(pd + s * vd) - gradient(pd)) / s).tolist() for s in STEPS]

    torch.manual_seed(SEED)
    a = torch.randn(50, 50)
    big = lambda z: torch.nn.functional.softplus(a @ z).sum()  # noqa: E731
    z, w = torch.randn(50), torch.randn(50)
    matches = bool(torch.allclose(jvp(grad(big), (z,), (w,))[1], hessian(big)(z) @ w, atol=1e-4))

    size = torch.finfo(torch.float32).bits // 8
    critic = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    sample = torch.tensor([[0.5, -1.0]], requires_grad=True)
    (gx,) = torch.autograd.grad(critic(sample).sum(), sample, create_graph=True)
    penalty = (gx.norm() - 1) ** 2
    penalty.backward()
    assert critic[0].weight.grad is not None
    return {
        "values": [f.item(), g.item(), h.item(), t.item()],
        "recorded": type(g.grad_fn).__name__,
        "plain_requires_grad": g_plain.requires_grad,
        "refused": refused,
        "gradient": gradient(p).tolist(),
        "hessian": hessian(surface)(p).tolist(),
        "hv": hv_forward.tolist(),
        "hv_reverse": hv_reverse.tolist(),
        "hv_functional": hv_functional.tolist(),
        "quotients": quotients,
        "matches": matches,
        "table": [(n, readable(n * n * size), readable(n * size)) for n in SIZES],
        "penalty": penalty.item(),
        "critic_grad": critic[0].weight.grad.abs().sum().item(),
    }


def vec(values: list[float]) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in values) + ")"


class HessianVectorFilm(Film):
    """The D.13 film: a gradient differentiated again."""

    film_id = "d13_hessian_vector"
    title = "D.13  Higher-order derivatives and Hessian-vector products"

    def construct(self) -> None:
        """Play the film."""
        self.n = d13_numbers()
        self.theme = get_theme()
        self.promise()
        self.graph_of_graph()
        self.forgot_create_graph()
        self.moving_gradient()
        self.three_ways()
        self.memory()
        self.penalty()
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

    def node(self, text: str, color: str, spot: Any) -> VGroup:
        """A labelled box."""
        label = self.code(text, 22, color)
        box = RoundedRectangle(
            width=label.width + 0.5, height=0.85, corner_radius=0.15, color=color, stroke_width=3
        )
        return VGroup(box, label.move_to(box)).move_to(spot)

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A gradient is a function too. Differentiate it again.", 30),
            self.words(
                "Curvature along v, without ever building the Hessian.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Second derivatives in PyTorch are a backward through a backward.")
        self.play(FadeOut(lines))

    # 1 and 2. The graph of the graph.
    def graph_of_graph(self) -> None:
        """Storyboard 1 and 2: x³, its recorded backward, and a second sweep."""
        n, t = self.n, self.theme
        f, g1, g2, g3 = n["values"]
        blue, orange, yellow = t.forward_color, t.gradient_color, t.highlight_color
        x = self.node(f"x = {fmt(X0)}", t.int_color, LEFT * 5 + UP * 1.6)
        cube = self.node("x³", blue, LEFT * 1.6 + UP * 1.6)
        out = self.node(f"f = {fmt(f)}", blue, RIGHT * 1.8 + UP * 1.6)
        forward = VGroup(
            Arrow(x.get_right(), cube.get_left(), buff=0.1, color=blue),
            Arrow(cube.get_right(), out.get_left(), buff=0.1, color=blue),
        )
        self.play(FadeIn(x), FadeIn(cube), FadeIn(out), Create(forward))
        self.say(f"f(x) = x³ at x = {fmt(X0)}. The forward pass records this graph.")
        call = self.code("g, = torch.autograd.grad(f, x, create_graph=True)", 20).move_to(
            RIGHT * 2.2 + UP * 0.4
        )
        self.play(FadeIn(call))
        back = self.node("3 · x²", orange, LEFT * 1.6 + DOWN * 0.9)
        g = self.node(f"g = {fmt(g1)}", orange, RIGHT * 1.8 + DOWN * 0.9)
        recorded = VGroup(
            Arrow(x.get_bottom(), back.get_left(), buff=0.1, color=orange),
            Arrow(back.get_right(), g.get_left(), buff=0.1, color=orange),
        )
        self.play(FadeIn(back), FadeIn(g), Create(recorded))
        self.say("With create_graph=True, the backward pass records its own steps as new nodes.")
        tag = self.code(f"g.grad_fn  # {n['recorded']}", 20, orange).next_to(g, RIGHT, buff=0.3)
        self.play(FadeIn(tag))
        self.say(f"So g = 3x² = {fmt(g1)} is not just a number: it has a graph of its own.")
        sweep = VGroup(
            Arrow(g.get_left(), back.get_right(), buff=0.1, color=yellow, stroke_width=6),
            Arrow(back.get_left(), x.get_bottom(), buff=0.1, color=yellow, stroke_width=6),
        )
        result = self.block(
            f"grad(g, x)  →  6x = {fmt(g2)}",
            f"grad again  →  6  = {fmt(g3)}",
            size=22,
        ).move_to(DOWN * 2.3)
        result.set_color(yellow)
        self.play(
            FadeOut(call), recorded.animate.set_opacity(0.3), Create(sweep), FadeIn(result[0])
        )
        self.say(f"A second backward runs through those orange nodes: f″ = 6x = {fmt(g2)}.")
        self.mark_poster()
        self.play(FadeIn(result[1]))
        self.say(f"Keep create_graph on and you can go again: f‴ = {fmt(g3)}.")
        self.clear()

    def forgot_create_graph(self) -> None:
        """Edge case: the same call without create_graph."""
        n, t = self.n, self.theme
        rows = self.block(
            "g, = torch.autograd.grad(x ** 3, x)        # no create_graph",
            f"g.requires_grad  # {n['plain_requires_grad']}",
            "torch.autograd.grad(g, x)",
            f"# RuntimeError: {n['refused']}",
            size=20,
        ).move_to(UP * 0.4)
        rows[3].set_color(t.error_color)
        self.play(FadeIn(rows[:2]))
        self.say("Without create_graph, PyTorch frees the backward and returns a plain number.")
        self.play(FadeIn(rows[2:]))
        self.say("There is nothing left to differentiate, so the second call fails.")
        self.clear()

    # 3. The moving gradient.
    def moving_gradient(self) -> None:
        """Storyboard 3: Hv as the rate of change of the gradient arrow."""
        n, t = self.n, self.theme
        orange, yellow = t.gradient_color, t.highlight_color
        plane = NumberPlane(
            x_range=[-0.5, 2.5, 0.5],
            y_range=[-0.5, 2.5, 0.5],
            x_length=5.4,
            y_length=5.4,
            background_line_style={"stroke_color": t.stroke_color, "stroke_opacity": 0.3},
        ).move_to(LEFT * 3.4 + DOWN * 0.45)
        step = ValueTracker(0.0)
        p, v = np.array(POINT), np.array(V)

        def where() -> np.ndarray:
            return p + step.get_value() * v

        def arrow_at(spot: np.ndarray, color: str) -> Arrow:
            g = grad(surface)(torch.tensor(spot, dtype=torch.float32)).numpy()
            tip = spot + ARROW * g
            return Arrow(plane.c2p(*spot), plane.c2p(*tip), buff=0, color=color, stroke_width=5)

        start = arrow_at(p, orange)
        dot = always_redraw(lambda: Dot(plane.c2p(*where()), color=t.text_color))
        moving = always_redraw(lambda: arrow_at(where(), orange))
        label = self.words("f(x, y) = x²y + y³", 26).move_to(
            RIGHT * 0.6 + UP * 2.2, aligned_edge=LEFT
        )
        self.play(Create(plane), FadeIn(label))
        self.play(FadeIn(dot), FadeIn(start))
        self.say(
            f"Now two inputs: f(x, y) = x²y + y³. At (1, 1) the gradient is {vec(n['gradient'])}."
        )
        self.add(moving)
        start.set_opacity(0.35)
        v_arrow = Arrow(
            plane.c2p(*p), plane.c2p(*(p + 0.5 * v)), buff=0, color=t.text_color, stroke_width=3
        )
        v_label = self.code("v = (1, 0)", 20).next_to(v_arrow, DOWN, buff=0.15)
        self.play(Create(v_arrow), FadeIn(v_label))
        self.say("Slide the point along v = (1, 0) and watch the gradient arrow.")
        self.play(step.animate.set_value(0.5), run_time=2)
        self.say("The point moved only in x, yet the arrow grew in y as well.")
        rows = VGroup(self.code("t       (∇f(p + tv) − ∇f(p)) / t", 20))
        for s, q in zip(STEPS, n["quotients"], strict=True):
            rows.add(self.code(f"{fmt(s):<7} {vec(q)}", 20, orange))
        rows.add(self.code(f"Hv      {vec(n['hv'])}", 22, yellow))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(
            label, DOWN, buff=0.5, aligned_edge=LEFT
        )
        self.play(FadeIn(rows[0]))
        for k, s in enumerate(STEPS):
            self.play(step.animate.set_value(s), FadeIn(rows[k + 1]), run_time=1)
        self.say("Divide the change of the arrow by how far the point moved, and shrink the step.")
        self.play(FadeIn(rows[-1]))
        self.say(
            f"The limit is Hv = {vec(n['hv'])}: how fast the gradient turns as you move along v."
        )
        self.say(
            "The y part comes from the off-diagonal ∂²f/∂x∂y = 2x. Moving in x changes the y slope."
        )
        self.play(step.animate.set_value(0.0))
        self.clear()

    def three_ways(self) -> None:
        """Hv three ways, and the check against the full Hessian."""
        n, t = self.n, self.theme
        rows = self.block(
            f"jvp(grad(f), (p,), (v,))             # {vec(n['hv'])}   forward over reverse",
            f"grad(g @ v), g with create_graph     # {vec(n['hv_reverse'])}   reverse over reverse",
            f"autograd.functional.hvp(f, p, v)     # {vec(n['hv_functional'])}",
            f"hessian(f)(p) @ v, n = 50, matches jvp(grad):  {n['matches']}",
            size=19,
        ).move_to(UP * 0.4)
        rows[:3].set_color(t.highlight_color)
        self.play(FadeIn(rows[0]))
        self.say("PyTorch's recommended recipe: a forward-mode JVP of the gradient function.")
        self.play(FadeIn(rows[1:3]))
        self.say("Reverse over reverse, and autograd.functional.hvp, give the same vector.")
        self.play(FadeIn(rows[3]))
        self.say("On a 50-input function, Hv matches the full Hessian times v.")
        self.say("But it never built that Hessian.")
        self.clear()

    # 4. Memory.
    def memory(self) -> None:
        """Storyboard 4 and the misconception: n² against n."""
        n, t = self.n, self.theme
        columns = (-3.6, -0.6, 2.6)
        table = [("parameters", "full H (n²)", "Hv (n)")]
        table += [(f"{size:,}", full, small) for size, full, small in n["table"]]
        colors = (t.text_color, t.error_color, t.highlight_color)
        rows = VGroup()
        for k, row in enumerate(table):
            y = 1.6 - 0.65 * k
            rows.add(
                VGroup(
                    *(
                        self.code(text, 22, t.text_color if k == 0 else color).move_to(
                            RIGHT * x + UP * y, aligned_edge=LEFT
                        )
                        for text, x, color in zip(row, columns, colors, strict=True)
                    )
                )
            )
        note = self.code("float32, 4 bytes per number", 18, t.muted_text_color).next_to(
            rows, DOWN, buff=0.4
        )
        self.play(FadeIn(rows[0]), FadeIn(note))
        self.say("A common belief: to use curvature you must build the Hessian.")
        for row in rows[1:]:
            self.play(FadeIn(row), run_time=0.8)
        self.say(f"For a billion parameters the Hessian needs {n['table'][-1][1]}.")
        self.say(f"Hv needs {n['table'][-1][2]}, the size of one gradient.")
        self.say("Hv costs about two gradients.")
        self.say("Newton-CG, sharpness studies and influence functions use only Hv.")
        self.clear()

    # 5. Gradient penalty.
    def penalty(self) -> None:
        """Storyboard 5: WGAN-GP trains through a gradient."""
        n, t = self.n, self.theme
        rows = self.block(
            "gx, = torch.autograd.grad(D(x).sum(), x, create_graph=True)",
            f"penalty = (gx.norm() - 1) ** 2      # {fmt(n['penalty'])}",
            "penalty.backward()",
            f"D[0].weight.grad.abs().sum()        # {fmt(n['critic_grad'])}",
            size=20,
        ).move_to(UP * 0.4)
        rows[3].set_color(t.gradient_color)
        self.play(FadeIn(rows[:2]))
        self.say("In WGAN-GP, the critic D is pushed to have input gradients of norm 1.")
        self.play(FadeIn(rows[2:]))
        self.say("The penalty is built from a gradient.")
        self.say("Training it means a backward through a backward.")
        self.say("create_graph=True is what lets the critic's weights receive that gradient.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("create_graph=True records the backward as a new graph", 26),
            self.words("a second backward through it gives second derivatives", 26),
            self.words("Hv: how the gradient changes as you move along v", 26),
            self.words("jvp(grad(f)) costs about two gradients and n memory", 26),
            self.words(
                "you never need the n x n Hessian to use curvature", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Curvature, one direction at a time.")
        self.wait(1)
