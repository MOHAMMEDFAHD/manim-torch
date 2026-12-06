"""D.10 Backpropagation through a small network.

One example goes forward through a 3-5-3 network with tanh, and the
cross-entropy loss is measured. Backward, the error signal δ starts at the
output as p - onehot(y), goes back through the same weights and is gated by
tanh's slope. Each weight's gradient is the δ at its head times the value at
its tail. One SGD step then lowers the loss.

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

    return {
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
        self.introduce()
        self.forward()
        self.backward()
        self.code()
        self.step()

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
        self.play(new.show_labels(*new.values, new.probs))
        self.say("One SGD step moves every weight a little against its gradient.")
        self.say(f"p for class {y} rises from {fmt(before.probs[y])} to {fmt(after.probs[y])}.")
        self.say(f"And the loss falls from {fmt(before.loss)} to {fmt(after.loss)}.")
        self.wait(1)
