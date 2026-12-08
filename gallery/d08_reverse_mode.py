"""D.08 Reverse-mode differentiation.

Goal: PyTorch records each operation while the forward pass runs, and saves
what each backward function will need. Backward then walks the record from the
output to the inputs. Each node's backward function turns the gradient it
receives into gradients for its inputs, and where two paths meet, the
gradients add up. One walk gives the gradient for every input.

Misunderstandings it corrects: that backward builds the full Jacobian (it
computes vᵀJ, one row at a time, and never forms J), and that ``.grad`` is
replaced on each backward (it accumulates, by the same adding rule, which is
why training loops call ``zero_grad()``).

Steps: the record and the saved tensors; the forward values; the walk back
through AddBackward0, SinBackward0 and MulBackward0; x's two gradients adding
up; the graph freed after backward, and a second backward refused; gradients
accumulating with ``retain_graph``; a vector output, where backward needs v
and returns vᵀJ, checked against ``torch.func.vjp`` and the full Jacobian; one
backward for every parameter of a layer.

Sources: PyTorch docs for ``Tensor.backward``, ``torch.autograd.grad``,
``torch.func.vjp``, ``torch.autograd.functional.jacobian``, the autograd
mechanics notes (saved tensors, retain_graph) and ``nn.Linear``.
Encyclopedia entry D.08.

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
VEC_POINT = (1.0, 2.0)
VS = ((1.0, 0.0), (0.0, 1.0))
LAYER = (1000, 1000)


def vec_f(v: torch.Tensor) -> torch.Tensor:
    """f(x0, x1) = (x0 · x1, sin x0): two outputs, so J is 2 by 2."""
    return torch.stack([v[0] * v[1], torch.sin(v[0])])


def _vec(t: torch.Tensor) -> str:
    return "[" + ", ".join(fmt(v) for v in t) + "]"


def _floats(values: Any) -> str:
    """Floats as written in code: [1., 0.]."""
    return "[" + ", ".join(f"{v:g}." for v in values) + "]"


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

    # What each backward function saved, read from the grad_fn objects.
    xs = torch.tensor(X, requires_grad=True)
    ws = torch.tensor(W, requires_grad=True)
    m = xs * ws
    sn = torch.sin(m)
    out = sn + xs
    saved = {
        "mul": (m.grad_fn._saved_self.item(), m.grad_fn._saved_other.item()),  # type: ignore[union-attr]
        "sin": sn.grad_fn._saved_self.item(),  # type: ignore[union-attr]
        "add": [a for a in dir(out.grad_fn) if a.startswith("_saved_") and "self" in a],
    }
    out.backward()
    try:
        out.backward()
    except RuntimeError as error:
        freed = str(error)
    else:  # pragma: no cover
        raise AssertionError("a second backward should fail")

    # .grad adds up over backward calls.
    xa = torch.tensor(X, requires_grad=True)
    ya = torch.sin(xa * W) + xa
    ya.backward(retain_graph=True)
    first = xa.grad.clone()  # type: ignore[union-attr]
    ya.backward()
    twice = xa.grad.clone()  # type: ignore[union-attr]

    # A vector output: backward needs v, and gives vᵀJ.
    point = torch.tensor(VEC_POINT, requires_grad=True)
    vec = vec_f(point)
    try:
        vec.backward()
    except RuntimeError as error:
        not_scalar = str(error)
    else:  # pragma: no cover
        raise AssertionError("backward on a vector output needs a gradient")
    rows = []
    for v in VS:
        point.grad = None
        vec.backward(torch.tensor(v), retain_graph=True)
        rows.append(point.grad.clone())  # type: ignore[union-attr]
    _, vjp_fn = torch.func.vjp(vec_f, torch.tensor(VEC_POINT))
    (func_row,) = vjp_fn(torch.tensor(VS[0]))
    jacobian = torch.autograd.functional.jacobian(vec_f, torch.tensor(VEC_POINT))

    layer = torch.nn.Linear(*LAYER)
    loss = layer(torch.ones(LAYER[0])).sum()
    loss.backward()
    filled = sum(p.grad.numel() for p in layer.parameters() if p.grad is not None)
    return {
        "saved": saved,
        "freed": freed,
        "freed_short": freed.split(" (")[0],
        "first": first,
        "twice": twice,
        "not_scalar": not_scalar,
        "rows": rows,
        "func_row": func_row,
        "jacobian": jacobian,
        "params": sum(p.numel() for p in layer.parameters()),
        "filled": filled,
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
        self.promise()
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
        self.after(n, formula)
        self.vector(n)
        self.cost(n)
        self.code(n)

    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """Plain text in the film's font."""
        return Text(
            text, font=self.theme.font, font_size=size, color=color or self.theme.text_color
        )

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line of code."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("Forward writes a record. Backward walks it back.", 32),
            self.words(
                "One walk gives the gradient of every input.", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("This is how loss.backward() trains every network in PyTorch.")
        self.play(FadeOut(lines))

    def after(self, n: dict[str, Any], formula: Text) -> None:
        """After backward: the graph is freed, and .grad accumulates."""
        self.play(FadeOut(self.graph_mob, *self.labels, formula))
        freed = VGroup(
            self.mono("y.backward()   # a second time"),
            self.words("RuntimeError: " + n["freed_short"], 22, self.theme.error_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        freed.move_to(UP * 1.6)
        self.play(FadeIn(freed[0]))
        self.play(FadeIn(freed[1]))
        self.say("Backward frees the saved tensors as it goes.")
        self.say("So a second backward has nothing to use, and PyTorch refuses.")
        acc = VGroup(
            self.mono("y.backward(retain_graph=True)"),
            self.mono(f"x.grad   # {fmt(n['first'])}"),
            self.mono("y.backward()"),
            self.mono(f"x.grad   # {fmt(n['twice'])}", color=self.theme.error_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        acc.next_to(freed, DOWN, buff=0.6).align_to(freed, LEFT)
        self.play(FadeIn(acc[:2]))
        self.say("retain_graph=True keeps them. Then run backward twice and read x.grad.")
        self.play(FadeIn(acc[2:]))
        self.say(
            f"{fmt(n['first'])} became {fmt(n['twice'])}. .grad is not replaced: "
            "new gradients add to it."
        )
        self.say(
            "It is the same rule as x's two paths. That is why training loops call zero_grad()."
        )
        self.play(FadeOut(freed), FadeOut(acc))

    def vector(self, n: dict[str, Any]) -> None:
        """A vector output: backward gives vᵀJ, one row at a time."""
        top = (
            VGroup(
                self.mono("f = lambda x: torch.stack([x[0] * x[1], torch.sin(x[0])])"),
                self.mono(f"y = f(torch.tensor({list(VEC_POINT)}, requires_grad=True))"),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            .move_to(UP * 2.3)
        )
        refuse = self.words("y.backward()  →  " + n["not_scalar"], 22, self.theme.error_color)
        refuse.next_to(top, DOWN, buff=0.4)
        self.play(FadeIn(top))
        self.play(FadeIn(refuse))
        self.say("Now y has two numbers. backward() refuses: which mix of them should it follow?")
        rows = VGroup(
            *(
                self.mono(f"y.backward(torch.tensor({_floats(v)}))  # x.grad = {_vec(r)}")
                for v, r in zip(VS, n["rows"], strict=True)
            )
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        rows.next_to(refuse, DOWN, buff=0.45).align_to(top, LEFT)
        self.play(FadeIn(rows[0]))
        self.say("Give it a vector v. Backward returns vᵀJ: here the first row of the Jacobian.")
        self.play(FadeIn(rows[1]))
        self.say("v = (0, 1) gives the second row. One backward, one row. J is never built.")
        jac = self.mono(
            "torch.autograd.functional.jacobian(f, x)  # "
            f"[{_vec(n['jacobian'][0])}, {_vec(n['jacobian'][1])}]",
            color=self.theme.highlight_color,
        )
        func = self.mono(
            f"torch.func.vjp(f, x)[1](torch.tensor({_floats(VS[0])}))  # {_vec(n['func_row'])}"
        )
        VGroup(jac, func).arrange(DOWN, aligned_edge=LEFT, buff=0.2).next_to(
            rows, DOWN, buff=0.45
        ).align_to(top, LEFT)
        self.play(FadeIn(jac), FadeIn(func))
        self.say("The full Jacobian agrees, row by row.")
        self.say("torch.func.vjp gives the same vᵀJ, as a function you can call.")
        self.play(FadeOut(VGroup(top, refuse, rows, jac, func)))

    def cost(self, n: dict[str, Any]) -> None:
        """One backward for every parameter."""
        lines = (
            VGroup(
                self.mono(f"layer = nn.Linear({LAYER[0]}, {LAYER[1]})"),
                self.mono(f"x = torch.ones({LAYER[0]})"),
                self.mono("loss = layer(x).sum();  loss.backward()"),
                self.words(
                    f"{n['params']:,} parameters, {n['filled']:,} gradients filled",
                    26,
                    self.theme.highlight_color,
                ),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        self.play(FadeIn(lines[:3]))
        self.say("A loss is one number. Its v is just 1, so one backward is all it takes.")
        self.play(FadeIn(lines[3]))
        self.say(f"That one walk fills a gradient for all {n['params']:,} parameters.")
        self.say("It costs only a small multiple of the forward pass.")
        self.say("That is why training uses reverse mode.")
        self.say("The price is memory: the saved tensors wait until backward runs.")
        self.play(FadeOut(lines))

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

        sx, sw = (fmt(v) for v in n["saved"]["mul"])
        notes = {
            "mul": f"saved {sx}, {sw}",
            "sin": f"saved {fmt(n['saved']['sin'])}",
            "add": "saved nothing",
        }
        saved = VGroup(
            *(
                self.small(text, self.theme.muted_text_color).next_to(
                    g.box(name).frame, DOWN, buff=0.12
                )
                for name, text in notes.items()
            )
        )
        self.play(FadeIn(saved))
        self.say(
            f"Each step also saved what its backward will need. MulBackward0 keeps x and w: "
            f"{sx} and {sw}."
        )
        self.say(
            f"SinBackward0 keeps its input, {fmt(n['saved']['sin'])}, to take a cosine later. "
            "Add needs nothing."
        )
        self.say("They stay in memory until backward runs.")
        self.say("That is why training needs more memory than just running a model.")
        self.play(FadeOut(saved))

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

    def code(self, n: dict[str, Any]) -> None:
        """The same numbers from y.backward()."""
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
        self.say("y.backward() does the walk we watched, and gives the same numbers.")
        self.play(
            AnimationGroup(
                Indicate(lines[4], color=self.theme.gradient_color),
                Indicate(lines[5], color=self.theme.gradient_color),
            )
        )
        self.play(FadeOut(lines))
        summary = VGroup(
            self.words("forward: record each op and save what backward needs", 26),
            self.words("backward: each node turns its gradient into its inputs' gradients", 26),
            self.words("paths that meet add up, and so do repeated backwards", 26),
            self.words(
                "one walk gives vᵀJ; for a scalar loss, every gradient",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(FadeIn(summary))
        self.say("Reverse mode: one walk back, every gradient, never the full Jacobian.")
        self.wait(1)

    def small(self, words: str, color: str) -> Text:
        """A short label in the gradient style."""
        size = self.theme.label_size * GRAPH_SCALE
        return Text(words, font=self.theme.font, font_size=size, color=color)
