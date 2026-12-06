"""D.08 Reverse-mode differentiation.

PyTorch records each operation while the forward pass runs. Backward then
walks the record from the output to the inputs. Each node's backward
function turns the gradient it receives into gradients for its inputs, and
where two paths meet, the gradients add up.

Render it with:

    manim -qm gallery/d08_reverse_mode.py ReverseModeFilm
"""

from __future__ import annotations

from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    AnimationGroup,
    FadeIn,
    FadeOut,
    Indicate,
    Text,
    Transform,
    VGroup,
)

from _film import Film
from manim_torch import CompGraph, OpRecorder, get_theme
from manim_torch.core.format import fmt
from manim_torch.core.recorder import Graph

X, W = 2.0, 3.0
GRAPH_SCALE = 1.3


def d08_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch.

    The local steps come from calling each node's own backward function
    (``AddBackward0`` and so on) on the gradient that reaches it.
    """
    x = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(W, dtype=torch.float64, requires_grad=True)
    with OpRecorder(names={"x": x, "w": w}) as rec:
        y = torch.sin(x * w) + x
    graph: Graph = rec.graph
    graph.check_against_autograd()
    graph.backward(y)

    mul, sin, add = (graph.node(i) for i in (2, 3, 4))
    add_to_sin, add_to_x = add.tensor.grad_fn(add.grad)  # type: ignore[union-attr]
    sin_to_mul = sin.tensor.grad_fn(sin.grad)  # type: ignore[union-attr]
    mul_to_x, mul_to_w = mul.tensor.grad_fn(mul.grad)  # type: ignore[union-attr]

    # The same gradients the usual way, to show they match.
    x2 = x.detach().clone().requires_grad_()
    w2 = w.detach().clone().requires_grad_()
    (torch.sin(x2 * w2) + x2).backward()

    return {
        "graph": graph,
        "y": y.detach(),
        "cos": torch.cos(mul.value),
        "add_to_sin": add_to_sin.detach(),
        "add_to_x": add_to_x.detach(),
        "sin_to_mul": sin_to_mul.detach(),
        "mul_to_x": mul_to_x.detach(),
        "mul_to_w": mul_to_w.detach(),
        "x_grad": x2.grad,
        "w_grad": w2.grad,
    }


class ReverseModeFilm(Film):
    """The D.08 film: record forward, then walk back from y to x and w."""

    film_id = "d08_reverse_mode"
    title = "D.08  Reverse-mode differentiation"

    def construct(self) -> None:
        """Play the film."""
        n = d08_numbers()
        self.theme = get_theme()
        formula = Text(
            f"y = sin(x · w) + x        x = {fmt(X)},  w = {fmt(W)}",
            font=self.theme.font,
            font_size=30,
            color=self.theme.text_color,
        ).move_to(UP * 2.75)
        self.play(FadeIn(formula))
        self.graph_mob = CompGraph(n["graph"]).scale(GRAPH_SCALE).shift(DOWN * 0.1)
        self.forward(n)
        self.backward(n)
        self.code(n, formula)

    def forward(self, n: dict[str, Any]) -> None:
        """Draw the record, then run the values through it, column by column."""
        g = self.graph_mob
        parts = [*g.arrows.values()]
        for box in g.boxes.values():
            parts += [box.frame, box.label] + ([box.value] if box.node.is_leaf else [])
        self.play(FadeIn(VGroup(*parts)))
        self.say("While the forward pass runs, PyTorch writes down every operation.")

        x, w = fmt(X), fmt(W)
        mul, sin, y = (fmt(g.box(i).node.value) for i in (2, 3, 4))
        words = {
            2: f"x · w = {x} · {w} = {mul}",
            3: f"sin({mul}) = {sin}",
            4: f"{sin} + {x} = {y}. That is y.",
        }
        for step, node in zip(g.forward_tokens().animations, (2, 3, 4), strict=True):
            self.play(step)
            self.play(FadeIn(g.box(node).value))
            self.say(words[node])

    def backward(self, n: dict[str, Any]) -> None:
        """Walk back from y, one backward function at a time."""
        g = self.graph_mob
        color = self.theme.gradient_color
        steps = g.backward_tokens().animations

        labels = {name: g.grad_label(name) for name in ("x", "w", "mul", "sin", "add")}
        self.labels = [labels[name] for name in ("w", "mul", "sin", "add")]

        self.play(FadeIn(labels["add"]))
        self.say("Backward starts at the end. The gradient of y with respect to itself is 1.")

        # Into add: AddBackward0 passes the gradient to both inputs.
        self.play(steps[0])
        x_part = self.small(fmt(n["add_to_x"]), color).move_to(labels["x"])
        self.labels.append(x_part)
        self.play(FadeIn(labels["sin"]), FadeIn(x_part))
        self.say(
            f"AddBackward0 passes {fmt(n['add_to_sin'])} to both of its inputs: "
            "to sin, and straight back to x."
        )

        # Into sin: SinBackward0 multiplies by cos of its input.
        self.play(steps[1])
        self.play(FadeIn(labels["mul"]))
        mul = fmt(g.box("mul").node.value)
        self.say(f"SinBackward0 multiplies by cos({mul}) = {fmt(n['cos'])}.")

        # Into mul: MulBackward0 swaps the inputs.
        self.play(steps[2])
        both = self.small(f"{fmt(n['add_to_x'])} + {fmt(n['mul_to_x'])}", color)
        both.move_to(x_part)
        self.play(Transform(x_part, both), FadeIn(labels["w"]))
        g_mul = fmt(g.box("mul").node.grad)
        self.say(
            f"MulBackward0 sends w × {g_mul} = {fmt(n['mul_to_x'])} to x "
            f"and x × {g_mul} = {fmt(n['mul_to_w'])} to w."
        )

        self.play(Transform(x_part, labels["x"]), Indicate(g.box("x").frame, color=color))
        self.say(
            f"x is used twice, so its two gradients add up: "
            f"{fmt(n['add_to_x'])} + {fmt(n['mul_to_x'])} = {fmt(g.box('x').node.grad)}."
        )
        self.mark_poster()
        self.say("One pass from y back to the start gave the gradient for every input.")

    def code(self, n: dict[str, Any], formula: Text) -> None:
        """The same numbers from y.backward()."""
        self.play(FadeOut(self.graph_mob, *self.labels))
        lines = VGroup(
            Text(f"x = torch.tensor({X}, requires_grad=True)", font="Monospace", font_size=24),
            Text(f"w = torch.tensor({W}, requires_grad=True)", font="Monospace", font_size=24),
            Text("y = torch.sin(x * w) + x", font="Monospace", font_size=24),
            Text("y.backward()", font="Monospace", font_size=24),
            Text(f"x.grad   # {fmt(n['x_grad'])}", font="Monospace", font_size=24),
            Text(f"w.grad   # {fmt(n['w_grad'])}", font="Monospace", font_size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        lines.set_color(self.theme.text_color).move_to(UP * 0.1)
        self.play(FadeIn(lines, shift=RIGHT * 0.2))
        self.say("y.backward() does exactly this walk, and gives the same numbers.")
        self.play(
            AnimationGroup(
                Indicate(lines[4], color=self.theme.gradient_color),
                Indicate(lines[5], color=self.theme.gradient_color),
            )
        )
        self.wait(1)

    def small(self, words: str, color: str) -> Text:
        """A short label in the gradient style."""
        size = self.theme.label_size * GRAPH_SCALE
        return Text(words, font=self.theme.font, font_size=size, color=color)
