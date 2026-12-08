"""D.10 Backpropagation through a small network.

Goal: one example goes forward through a 3-5-3 network with tanh, and the
cross-entropy loss is measured. Backward, the error signal δ starts at the
output as p - onehot(y), goes back through the same weights and is gated by
tanh's slope. Each weight's gradient is the δ at its head times the value at
its tail. One SGD step then lowers the loss. For a batch the same formulas
become matrix products, and the bias gradient is δ summed over the batch.

Misunderstanding it corrects: that backprop sends the loss itself backward.
It sends δ, one number per unit, through Wᵀ and the activation's slope; each
tanh slope is at most 1, so in deep stacks of tanh δ shrinks layer by layer
and the first layers learn slowly.

Steps: the network; forward to p and L; δ² and the layer-2 gradients; δ¹
through W²ᵀ and 1 - a²; layer-1 gradients; the same in PyTorch, checked with
allclose; one SGD step; a batch of 4, with ΔᵀX and the bias summed over the
batch; tanh saturating on large inputs; gradient size by depth in a 10-layer
tanh network.

Sources: PyTorch docs for ``nn.Linear``, ``nn.Tanh``,
``nn.functional.cross_entropy`` (mean reduction), ``Tensor.backward`` and
``torch.allclose``. Encyclopedia entry D.10.

Render it with:

    manim -qm gallery/d10_backprop_mlp.py BackpropFilm
"""

from __future__ import annotations

from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Circle,
    FadeIn,
    FadeOut,
    Rectangle,
    ReplacementTransform,
    Text,
    Transform,
    VGroup,
)
from torch import nn
from torch.nn import functional

from _film import Film
from manim_torch import CodePanel, MLPDiagram, get_theme
from manim_torch.core.format import fmt
from manim_torch.core.mlp import mlp_trace, sgd_step

SEED = 0
LR = 0.5
BATCH = 4
SATURATE = 10.0
DEPTH, WIDTH = 10, 16
CODE = """
import torch
from torch import nn
from torch.nn import functional as F
torch.manual_seed(0)
X = torch.randn(4, 3)
l1, l2 = nn.Linear(3, 5), nn.Linear(5, 3)
x, y = X[:1], torch.tensor([0])
a1 = torch.tanh(l1(x))
z2 = l2(a1)
loss = F.cross_entropy(z2, y)
loss.backward()
d2 = z2.softmax(1) - F.one_hot(y, 3)
d1 = (d2 @ l2.weight) * (1 - a1**2)
print(torch.allclose(l1.weight.grad, d1.T @ x))
print(round(loss.item(), 3))
"""
CODE_STEPS = [
    None,
    None,
    None,
    None,
    "the same seed as the diagram",
    None,
    "the first example, class 0",
    "a¹ = tanh(z¹)",
    "z² = W²a¹ + b²",
    "L = -log p_y",
    "autograd fills every .grad",
    "δ² = p - onehot(y)",
    "δ¹ = (W²ᵀ δ²) ⊙ (1 - a¹²)",
    "∂L/∂W¹ = δ¹ xᵀ ?",
    None,
]
EQUATIONS = [
    "z¹ = W¹x + b¹",
    "a¹ = tanh(z¹)",
    "z² = W²a¹ + b²",
    "p = softmax(z²)",
    "L = -log p_y",
    "δ² = p - onehot(y)",
    "∂L/∂W² = δ² a¹ᵀ",
    "δ¹ = (W²ᵀ δ²) ⊙ (1 - a¹²)",
    "∂L/∂W¹ = δ¹ xᵀ",
]


def d10_setup() -> tuple[nn.Sequential, torch.Tensor, int]:
    """The network and the example: the first row of the seeded batch."""
    torch.manual_seed(SEED)
    x, y = torch.randn(4, 3), torch.tensor([0, 2, 1, 2])
    model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 3))
    return model, x[0], int(y[0])


def vec(v: torch.Tensor) -> str:
    """A vector written as (a, b, c), with fmt for each number."""
    return "(" + ", ".join(fmt(e) for e in v) + ")"


def factor(v: torch.Tensor) -> str:
    """A number for a product: negative ones go in brackets."""
    text = fmt(v)
    return f"({text})" if text.startswith("-") else text


def biggest(grad: torch.Tensor) -> tuple[int, int]:
    """The (row, column) of the largest |gradient|."""
    i, j = divmod(int(grad.abs().argmax()), grad.shape[1])
    return i, j


def d10_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    model, x, y = d10_setup()
    trace = mlp_trace(model, x, y)
    l1, l2 = trace.layers
    stepped = sgd_step(model, x, y, LR)
    after = mlp_trace(stepped, x, y)

    # The usual way, as in the code beat: nn modules, loss.backward(), then
    # the textbook formulas checked with allclose.
    m = d10_setup()[0]
    x1 = x.unsqueeze(0)
    z1 = m[0](x1)
    a1 = torch.tanh(z1)
    z2 = m[2](a1)
    loss = functional.cross_entropy(z2, torch.tensor([y]))
    loss.backward()
    d2 = z2.softmax(1) - functional.one_hot(torch.tensor([y]), 3)
    d1 = (d2 @ m[2].weight) * (1 - a1**2)
    assert m[0].weight.grad is not None
    check = bool(torch.allclose(m[0].weight.grad, d1.T @ x1, atol=1e-6))

    # The whole batch: the same formulas as matrix products.
    torch.manual_seed(SEED)
    xb, yb = torch.randn(BATCH, 3), torch.tensor([0, 2, 1, 2])
    mb = d10_setup()[0]
    z1b = mb[0](xb)
    a1b = torch.tanh(z1b)
    z2b = mb[2](a1b)
    batch_loss = functional.cross_entropy(z2b, yb)
    batch_loss.backward()
    d2b = (z2b.softmax(1) - functional.one_hot(yb, 3)) / BATCH  # mean reduction
    d1b = (d2b @ mb[2].weight) * (1 - a1b**2)
    assert mb[0].weight.grad is not None and mb[2].weight.grad is not None
    assert mb[2].bias.grad is not None
    batch = {
        "d2_shape": tuple(d2b.shape),
        "w2_shape": tuple((d2b.T @ a1b).shape),
        "w2": bool(torch.allclose(mb[2].weight.grad, d2b.T @ a1b, atol=1e-6)),
        "b2": bool(torch.allclose(mb[2].bias.grad, d2b.sum(0), atol=1e-6)),
        "w1": bool(torch.allclose(mb[0].weight.grad, d1b.T @ xb, atol=1e-6)),
        "loss": float(batch_loss.detach()),
    }

    # Saturation: the same first layer on x and on 10x.
    with torch.no_grad():
        slopes = [1 - torch.tanh(model[0](k * x)) ** 2 for k in (1.0, SATURATE)]

    # Depth: gradient size of each layer in a deep tanh network.
    torch.manual_seed(SEED)
    linears = [nn.Linear(WIDTH, WIDTH) for _ in range(DEPTH)]
    deep = nn.Sequential(*(m for lin in linears for m in (lin, nn.Tanh())), nn.Linear(WIDTH, 1))
    deep(torch.randn(8, WIDTH)).pow(2).mean().backward()
    depth = [float(lin.weight.grad.norm()) for lin in linears if lin.weight.grad is not None]
    return {
        "batch": batch,
        "slopes": slopes,
        "depth": depth,
        "model": model,
        "x": x,
        "y": y,
        "trace": trace,
        "edge2": biggest(l2.weight_grad),
        "edge1": biggest(l1.weight_grad),
        "after": after,
        "stepped": stepped,
        "check": check,
        "loss_backward": float(loss.detach()),
    }


class BackpropFilm(Film):
    """The D.10 film: forward, backward and one step, on a 3-5-3 network."""

    film_id = "d10_backprop_mlp"
    title = "D.10  Backpropagation through a small network"

    def construct(self) -> None:
        """Play the film."""
        n = d10_numbers()
        self.n = n
        self.theme = get_theme()
        self.net = MLPDiagram(n["model"], n["x"], n["y"]).shift(RIGHT * 2.2 + DOWN * 0.1)
        self.equations = VGroup(*(self.text(line, size=24) for line in EQUATIONS))
        self.equations.arrange(DOWN, aligned_edge=LEFT, buff=0.22).to_edge(LEFT, buff=0.5)
        self.equations.shift(DOWN * 0.1)
        self.equations.set_color(self.theme.muted_text_color)
        self.promise()
        self.introduce()
        self.forward()
        self.backward()
        self.code()
        self.step()
        self.play(FadeOut(self.net), FadeOut(self.equations))
        self.batch()
        self.saturation()
        self.depth()
        self.summary()

    def mono(self, words: str, size: float = 22, color: str | None = None) -> Text:
        """A line of code."""
        return Text(words, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.text("Backprop sends an error δ back through the network.", size=30),
            self.text(
                "Each weight's gradient is δ at its head times the value at its tail.",
                self.theme.highlight_color,
                24,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We follow one example through a small network, then a batch, then depth.")
        self.play(FadeOut(lines))

    def batch(self) -> None:
        """A batch of 4: the same formulas as matrix products."""
        b = self.n["batch"]
        rows = [
            ("Δ² = (P - onehot(Y)) / 4", f"shape {b['d2_shape']}"),
            ("∂L/∂W² = Δ²ᵀ A¹", f"shape {b['w2_shape']}, allclose {b['w2']}"),
            ("∂L/∂b² = Δ².sum(0)", f"allclose {b['b2']}"),
            ("∂L/∂W¹ = Δ¹ᵀ X", f"allclose {b['w1']}"),
        ]
        code = self.mono(f"X = torch.randn({BATCH}, 3);  Y = torch.tensor([0, 2, 1, 2])")
        lines = VGroup(code)
        for formula, note in rows:
            left = self.mono(formula)
            right = self.mono(f"# {note}", color=self.theme.muted_text_color)
            lines.add(VGroup(left, right).arrange(RIGHT, buff=0.4))
        lines.arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        for row in lines[1:]:
            row[1].align_to(lines[0], LEFT).shift(RIGHT * 5.6)
        lines.move_to(UP * 0.4)
        self.play(FadeIn(lines[0]))
        self.say(f"Training uses a batch. Here {BATCH} examples go through at once.")
        self.play(FadeIn(lines[1]))
        self.say(
            f"Each example gets its own row of δ. cross_entropy averages, so δ is divided by "
            f"{BATCH}."
        )
        self.play(FadeIn(lines[2]))
        self.say("Every weight gradient is now a sum over the batch: one matrix product, Δᵀ A.")
        self.play(FadeIn(lines[3]))
        self.say("A bias is added to every example, so its gradient is δ summed over the batch.")
        self.play(FadeIn(lines[4]))
        self.say("All three match what loss.backward() put in .grad.")
        self.play(FadeOut(lines))

    def bars(
        self, values: list[float], color: str, height: float, width: float, gap: float = 0.25
    ) -> VGroup:
        """A row of bars on a common base, tallest = height."""
        top = max(values) or 1.0
        group = VGroup(
            *(
                Rectangle(
                    width=width,
                    height=max(height * v / top, 0.02),
                    fill_color=color,
                    fill_opacity=0.85,
                    stroke_width=0,
                )
                for v in values
            )
        ).arrange(RIGHT, buff=gap, aligned_edge=DOWN)
        return group

    def saturation(self) -> None:
        """Edge case: tanh flattens on large inputs and blocks δ."""
        small, large = (s.tolist() for s in self.n["slopes"])
        rows = VGroup()
        for name, slopes in (("x", small), (f"{fmt(SATURATE)} · x", large)):
            bars = self.bars([*slopes, 1.0], self.theme.gradient_color, 1.3, 0.9, gap=0.5)
            bars.remove(bars[-1])  # the 1.0 only fixes the scale: slope 1 = full height
            numbers = VGroup(
                *(
                    self.text(fmt(v), size=18).next_to(bar, DOWN, buff=0.12)
                    for v, bar in zip(slopes, bars, strict=True)
                )
            )
            label = self.text(f"input {name}", size=24).next_to(bars, LEFT, buff=0.6)
            rows.add(VGroup(label, bars, numbers))
        rows.arrange(DOWN, buff=0.5).move_to(DOWN * 0.3)
        rows[1][1:].align_to(rows[0][1], LEFT)
        rows[1][0].next_to(rows[1][1], LEFT, buff=0.6)
        title = self.text("tanh's slope 1 - a² at the 5 hidden units", size=26).to_edge(
            UP, buff=0.8
        )
        self.play(FadeIn(title), FadeIn(rows[0]))
        self.say("δ¹ is multiplied by tanh's slope, 1 - a², at each hidden unit.")
        self.play(FadeIn(rows[1]))
        self.say(f"Make the input {fmt(SATURATE)} times bigger. tanh flattens out near ±1.")
        self.say("Its slope drops to about 0, so almost no δ gets through to the first layer.")
        self.say("That is why inputs are normalised and weights start small.")
        self.play(FadeOut(rows), FadeOut(title))

    def depth(self) -> None:
        """Gradient size by layer in a deep tanh network."""
        sizes = self.n["depth"]
        bars = self.bars(sizes, self.theme.gradient_color, 3.0, 0.5).move_to(DOWN * 0.3)
        names = VGroup(
            *(
                self.text(str(k + 1), size=18).next_to(bar, DOWN, buff=0.12)
                for k, bar in enumerate(bars)
            )
        )
        first = self.text(fmt(sizes[0]), size=20).next_to(bars[0], UP, buff=0.12)
        last = self.text(fmt(sizes[-1]), size=20).next_to(bars[-1], UP, buff=0.12)
        title = self.text(
            f"size of each layer's weight gradient, {DEPTH} tanh layers", size=26
        ).to_edge(UP, buff=1.0)
        axis = self.text("layer: input side → output side", size=20).next_to(names, DOWN, 0.2)
        self.play(FadeIn(title))
        self.play(FadeIn(bars, lag_ratio=0.1), FadeIn(names), FadeIn(axis), run_time=2)
        self.say(f"Now {DEPTH} layers of Linear and tanh, and the size of each layer's gradient.")
        self.play(FadeIn(first), FadeIn(last))
        ratio = sizes[-1] / sizes[0]
        self.say(
            f"The last layer gets {fmt(sizes[-1])}; the first gets {fmt(sizes[0])}, "
            f"about {fmt(round(ratio))} times less."
        )
        self.say("Every layer multiplies δ by Wᵀ and a slope below 1, so it shrinks on the way.")
        self.say("These are vanishing gradients: the early layers learn slowly.")
        self.play(FadeOut(VGroup(title, bars, names, first, last, axis)))

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.text("δ² = p - onehot(y) at the output", size=26),
            self.text("δ goes back through Wᵀ, times the activation's slope", size=26),
            self.text("∂L/∂W = δ × input, summed over the batch", size=26),
            self.text(
                "backprop sends δ, not the loss, and it can shrink with depth",
                size=26,
                color=self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(FadeIn(lines))
        self.say("loss.backward() does all of this, for every weight, in one walk.")
        self.wait(1)

    def text(self, words: str, color: str | None = None, size: float = 26) -> Text:
        """A label in the theme's font."""
        return Text(
            words, font=self.theme.font, font_size=size, color=color or self.theme.text_color
        )

    def focus(self, *lines: int) -> None:
        """Light up these equation lines and dim the rest."""
        self.play(
            *(
                eq.animate.set_color(
                    self.theme.highlight_color if k in lines else self.theme.muted_text_color
                )
                for k, eq in enumerate(self.equations)
            ),
            run_time=0.4,
        )

    def introduce(self) -> None:
        """Beat 1: the network."""
        self.play(FadeIn(self.net), FadeIn(self.equations))
        sizes = self.n["trace"].sizes
        self.say(
            f"A network with {sizes[0]} inputs, {sizes[1]} hidden neurons and {sizes[2]} outputs."
        )
        self.say("Thicker lines are bigger weights: blue ones are positive, red ones negative.")

    def forward(self) -> None:
        """Beats 2 to 5: the forward pass and the loss."""
        n, net, trace = self.n, self.net, self.n["trace"]
        steps = net.forward_animation().animations
        self.play(steps[0])
        self.say(f"One example goes in: x = {vec(trace.x)}.")

        self.focus(0, 1)
        self.play(steps[1])
        self.play(steps[2])
        self.say("The first layer mixes x with W¹, adds b¹, and tanh squashes the result.")

        self.focus(2)
        self.play(steps[3])
        self.play(steps[4])
        self.say("The second layer turns those 5 numbers into 3 scores.")

        self.focus(3)
        self.play(steps[5])
        self.say(f"softmax turns the scores into probabilities: {vec(trace.probs)}.")

        self.focus(4)
        y = n["y"]
        ring = Circle(radius=0.52, color=self.theme.highlight_color).move_to(net.neurons[-1][y])
        self.play(FadeIn(ring))
        self.say(
            f"The right answer is class {y}, so the loss is "
            f"-log {fmt(trace.probs[y])} = {fmt(trace.loss)}."
        )
        self.play(FadeOut(ring))

    def edge_label(self, k: int, i: int, j: int, words: str) -> VGroup:
        """A gradient label on the middle of one line."""
        line = self.net.edge(k, i, j)
        label = self.text(words, self.theme.gradient_color, 20)
        return self.backed(label.move_to(line.get_center()))

    def backward(self) -> None:
        """Beats 6 to 9: δ at the output, layer 2 gradients, δ¹, layer 1 gradients."""
        n, net, trace = self.n, self.net, self.n["trace"]
        l1, l2 = trace.layers
        steps = net.backward_animation().animations

        self.focus(5)
        self.play(steps[0])
        self.say(f"Backward starts at the output: δ² = p - onehot(y) = {vec(l2.delta)}.")

        self.focus(6)
        i, j = n["edge2"]
        self.play(Transform(net.edges[1], net.gradient_edges(1)))
        label = self.edge_label(1, i, j, fmt(l2.weight_grad[i, j]))
        self.play(FadeIn(label))
        self.say("Each weight's gradient is the δ at its head times the value at its tail.")
        self.say(
            f"The biggest here: {factor(l2.delta[i])} × {factor(l1.a[j])} "
            f"= {fmt(l2.weight_grad[i, j])}."
        )
        self.mark_poster()
        self.play(FadeOut(label), Transform(net.edges[1], net.weight_edges(1)))

        self.focus(7)
        self.play(steps[1])
        self.play(steps[2])
        self.say("δ² goes back through the same weights, then tanh's slope, 1 - a², scales it.")
        self.say(f"That gives δ¹ = {vec(l1.delta)}.")

        self.focus(8)
        i, j = n["edge1"]
        self.play(Transform(net.edges[0], net.gradient_edges(0)))
        label = self.edge_label(0, i, j, fmt(l1.weight_grad[i, j]))
        self.play(FadeIn(label))
        self.say(
            f"Same rule one layer down: {factor(l1.delta[i])} × {factor(trace.x[j])} "
            f"= {fmt(l1.weight_grad[i, j])}."
        )
        self.play(FadeOut(label), Transform(net.edges[0], net.weight_edges(0)))

    def code(self) -> None:
        """Beat 10: the formulas checked against loss.backward(), in code that really runs."""
        panel = CodePanel(CODE, steps=CODE_STEPS, font_size=16)
        panel.to_edge(LEFT, buff=0.4).shift(UP * 0.2)
        self.play(FadeOut(self.equations), FadeOut(self.net), FadeIn(panel))
        self.say("The same steps in PyTorch. This code runs while the film renders.")
        for line in (
            CODE_STEPS.index("δ² = p - onehot(y)"),
            CODE_STEPS.index("δ¹ = (W²ᵀ δ²) ⊙ (1 - a¹²)"),
        ):
            self.play(panel.focus(line))
            self.wait(1)
        self.play(panel.focus(len(CODE_STEPS) - 2))
        self.play(panel.output())
        same, loss = panel.output_lines
        self.say(f"allclose prints {same}: the formulas give exactly what loss.backward() gives.")
        self.say(f"And the loss is {loss}, the same as in the diagram.")
        self.play(FadeOut(panel), FadeIn(self.net))

    def step(self) -> None:
        """Beat 11: one SGD step."""
        n, net = self.n, self.net
        before, after = n["trace"], n["after"]
        y = n["y"]
        new = MLPDiagram(n["stepped"], n["x"], y).shift(RIGHT * 2.2 + DOWN * 0.1)
        rule = self.backed(self.text(f"W ← W - {fmt(LR)} · ∂L/∂W", size=28)).to_edge(LEFT, buff=0.8)
        self.play(FadeIn(rule), net.hide_labels(*net.deltas[1:], net.probs))
        self.play(ReplacementTransform(net, new), run_time=2)
        self.net = new
        self.play(new.show_labels(*new.values, new.probs))
        self.say("One SGD step moves every weight a little against its gradient.")
        self.say(f"p for class {y} rises from {fmt(before.probs[y])} to {fmt(after.probs[y])}.")
        self.say(f"And the loss falls from {fmt(before.loss)} to {fmt(after.loss)}.")
        self.play(FadeOut(rule))
