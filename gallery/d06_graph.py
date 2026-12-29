"""D.06 The computational graph.

Goal: while the forward pass runs, PyTorch records each operation as a node
in a graph. Leaves are the tensors you made with requires_grad; every result
remembers the backward function that made it in grad_fn, and grad_fn's
next_functions link back to the inputs. backward() walks that graph from the
output to the leaves, adding the gradients of every path into a leaf, and
then frees it.

Misunderstanding it corrects: that the graph is built once, like a model
definition. It is recorded anew on every forward pass (define-by-run), so an
if in the code changes the graph, and it is thrown away after backward().

Steps: the code on the left, an empty canvas on the right; the leaves x and
w; x·w, sin and + x appear line by line with their values; x feeds two
nodes; the nodes relabelled with the names PyTorch gives them, and the edges
turned round to follow next_functions; backward, with x.grad the sum of its
two paths; a second backward refused, because the graph was freed; the same
gradients worked out by hand; the values each node saves for backward, and
an in-place change that breaks them; a non-leaf's .grad, which is None
unless kept; gradients adding up over two backward calls, and zero_grad in
a training loop; no_grad and detach record nothing; an if that records
MulBackward0 one time and NegBackward0 the next.

Design choices: the graph is drawn by hand, left to right in the order the
lines run, rather than with an automatic layout, so it grows in step with
the code. Every name on a node is read from the tensors PyTorch built.

Sources: PyTorch docs for ``Tensor.grad_fn``, ``Tensor.is_leaf``,
``Tensor.retain_grad``, ``Tensor.backward`` (``retain_graph``),
``torch.no_grad``, ``Tensor.detach`` and ``torch.optim.Optimizer.zero_grad``;
the autograd mechanics notes ("Saved tensors", "In-place operations").
Encyclopedia entry D.06, https://deepmanim.org/concepts/d06.

Render it with:

    manim -qm gallery/d06_graph.py GraphFilm
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
from manim import (
    DOWN,
    LEFT,
    UP,
    Arrow,
    Create,
    FadeIn,
    FadeOut,
    Indicate,
    RoundedRectangle,
    Text,
    Transform,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import CodePanel, get_theme
from manim_torch.core.format import fmt

X, W = 2.0, 3.0

CODE = """
import torch
x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
a = x * w
b = torch.sin(a)
y = b + x
print(y.grad_fn.name())
"""

# Node positions on screen, left to right in the order the code runs.
SPOTS = {
    "x": (0.1, -1.7),
    "w": (0.1, 1.0),
    "a": (2.2, -0.2),
    "b": (4.2, -0.2),
    "y": (6.0, -1.3),
}
EDGES = (("x", "a"), ("w", "a"), ("a", "b"), ("b", "y"), ("x", "y"))


def short(name: str) -> str:
    """torch::autograd::AccumulateGrad → AccumulateGrad."""
    return name.split("::")[-1]


def d06_numbers() -> dict[str, Any]:
    """Every number and name the film shows, read from PyTorch."""
    x = torch.tensor(X, requires_grad=True)
    w = torch.tensor(W, requires_grad=True)
    a = x * w
    b = torch.sin(a)
    y = b + x
    a.retain_grad()
    b.retain_grad()
    add = y.grad_fn
    assert add is not None and b.grad_fn is not None and a.grad_fn is not None
    acc_x_via_add = add.next_functions[1][0]
    acc_x_via_mul = a.grad_fn.next_functions[0][0]
    names = {
        "x": short(acc_x_via_mul.name()),
        "w": short(a.grad_fn.next_functions[1][0].name()),
        "a": a.grad_fn.name(),
        "b": b.grad_fn.name(),
        "y": add.name(),
    }
    links = {
        "y": [short(f.name()) for f, _ in add.next_functions],
        "b": [short(f.name()) for f, _ in b.grad_fn.next_functions],
        "a": [short(f.name()) for f, _ in a.grad_fn.next_functions],
    }
    leaves = {"x": x.is_leaf, "a": a.is_leaf, "x_grad_fn": x.grad_fn is None}
    values = {"x": X, "w": W, "a": a.item(), "b": b.item(), "y": y.item()}

    y.backward()
    assert x.grad is not None and w.grad is not None and a.grad is not None and b.grad is not None
    # Read the gradients now: the failed second backward below still adds into b.grad.
    grads = {
        "y": 1.0,
        "b": b.grad.item(),
        "a": a.grad.item(),
        "x": x.grad.item(),
        "w": w.grad.item(),
    }
    via_mul = (a.grad * w).item()
    (via_add,) = torch.autograd.grad(b.detach() + x, x)
    try:
        y.backward()
        again = ""
    except RuntimeError as e:
        again = str(e).split(" (")[0]

    with torch.no_grad():
        quiet = x * w

    x2 = torch.tensor(X, requires_grad=True)
    w2 = torch.tensor(W, requires_grad=True)
    a2 = x2 * w2
    b2 = torch.sin(a2)
    y2 = b2 + x2
    assert a2.grad_fn is not None and b2.grad_fn is not None
    saved = {
        "mul": (a2.grad_fn._saved_self.item(), a2.grad_fn._saved_other.item()),  # type: ignore[attr-defined]
        "sin": b2.grad_fn._saved_self.item(),  # type: ignore[attr-defined]
    }
    y2.backward(retain_graph=True)
    assert x2.grad is not None
    first = x2.grad.item()
    with warnings.catch_warnings():
        # PyTorch warns when .grad of a non-leaf is read: that warning is the point here.
        warnings.simplefilter("ignore", UserWarning)
        non_leaf_grad = a2.grad  # None: a2 is not a leaf and retain_grad was not called
    y2.backward()
    second = x2.grad.item()

    x3 = torch.tensor(X, requires_grad=True)
    a3 = x3 * 3
    b3 = torch.sin(a3)
    a3.mul_(2)
    try:
        b3.backward()
        inplace = ""
    except RuntimeError as e:
        inplace = str(e).split(":")[0]

    def branch(t: float) -> str:
        v = torch.tensor(t, requires_grad=True)
        out = v * 2 if v > 0 else -v
        assert out.grad_fn is not None
        return out.grad_fn.name()

    return {
        "values": values,
        "names": names,
        "links": links,
        "same_leaf_node": acc_x_via_add is acc_x_via_mul,
        "leaves": leaves,
        "grads": grads,
        "via_mul": via_mul,
        "via_add": via_add.item(),
        "again": again,
        "no_grad": (quiet.grad_fn is None, quiet.requires_grad),
        "saved": saved,
        "accum": (first, second),
        "non_leaf_none": non_leaf_grad is None,
        "inplace": inplace,
        "detached": (x.detach() * 3).grad_fn is None,
        "branch": {1.0: branch(1.0), -1.0: branch(-1.0)},
    }


class GraphFilm(Film):
    """The D.06 film: the graph PyTorch records while the code runs."""

    film_id = "d06_graph"
    title = "D.06  The computational graph"

    def construct(self) -> None:
        """Play the film."""
        self.n = d06_numbers()
        self.theme = get_theme()
        self.promise()
        self.build()
        self.fan_out()
        self.relabel()
        self.backward()
        self.freed()
        self.by_hand()
        self.saved()
        self.accumulate()
        self.dynamic()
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
            self.words("As your code runs, PyTorch writes down every operation.", 28),
            self.words(
                "That record is the graph backward() walks.", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("We watch the graph grow line by line, read its real names, then watch it go.")
        self.say("Knowing this graph explains most autograd errors you will ever meet.")
        self.play(FadeOut(lines))

    # Nodes and edges.
    def node(self, key: str, top: str, bottom: str, leaf: bool) -> VGroup:
        """A box with a name on top and a value below."""
        t = self.theme
        color = t.int_color if leaf else t.forward_color
        box = RoundedRectangle(
            width=1.85, height=0.95, corner_radius=0.15, color=color, stroke_width=3
        )
        name = self.code(top, 18, color)
        value = self.code(bottom, 18)
        VGroup(name, value).arrange(DOWN, buff=0.12).move_to(box)
        group = VGroup(box, name, value)
        return group.move_to(np.array([*SPOTS[key], 0.0]))

    def edge(self, a: str, b: str, color: str | None = None) -> Arrow:
        """An arrow from node a to node b."""
        start, end = self.nodes[a][0], self.nodes[b][0]
        return Arrow(
            start.get_center(),
            end.get_center(),
            buff=0.55,
            color=color or self.theme.stroke_color,
            stroke_width=3,
        )

    def build(self) -> None:
        """Storyboard 1 to 3: the code runs and the graph grows."""
        n = self.n
        v = n["values"]
        panel = CodePanel(CODE, font_size=15)
        panel.to_edge(LEFT, buff=0.3).shift(UP * 0.3)
        self.panel = panel
        self.play(FadeIn(panel))
        self.say("The code on the left. The canvas on the right is empty: nothing has run yet.")
        labels = {"x": "x", "w": "w", "a": "x * w", "b": "sin", "y": "+"}
        self.nodes: dict[str, VGroup] = {}
        self.edges: dict[tuple[str, str], Arrow] = {}
        for line, key in ((1, "x"), (2, "w")):
            self.nodes[key] = self.node(key, labels[key], f"= {fmt(v[key])}", leaf=True)
            self.play(panel.focus(line), FadeIn(self.nodes[key]))
        self.say("x and w are leaves: tensors we made ourselves, with requires_grad=True.")
        self.say("requires_grad tells PyTorch to record everything computed from them.")
        notes = {
            "a": f"a = x · w = {fmt(v['a'])}.",
            "b": f"b = sin(a) = {fmt(v['b'])}.",
            "y": f"y = b + x = {fmt(v['y'])}.",
        }
        for line, key in ((3, "a"), (4, "b"), (5, "y")):
            self.nodes[key] = self.node(key, labels[key], f"= {fmt(v[key])}", leaf=False)
            new_edges = [(s, e) for s, e in EDGES if e == key]
            for s, e in new_edges:
                self.edges[(s, e)] = self.edge(s, e)
            self.play(
                panel.focus(line),
                FadeIn(self.nodes[key]),
                *(Create(self.edges[k]) for k in new_edges),
            )
            self.say(f"Line {line} runs, and a node appears: {notes[key]}")

    def fan_out(self) -> None:
        """Storyboard 4: x feeds two nodes."""
        t = self.theme
        focus = t.highlight_color
        both = [self.edges[("x", "a")], self.edges[("x", "y")]]
        self.play(
            *(e.animate.set_color(focus).set_stroke(width=6) for e in both),
            Indicate(self.nodes["x"], color=focus),
        )
        self.say("x is used twice: once in x · w, and again in the final + x.")
        self.say("Two paths lead back to x. Its gradient will have to add up both of them.")
        self.play(*(e.animate.set_color(t.stroke_color).set_stroke(width=3) for e in both))

    def relabel(self) -> None:
        """Storyboard 5: the names PyTorch gives the nodes, and edges that point back."""
        n, t = self.n, self.theme
        names = n["names"]
        self.play(self.panel.focus(6), self.panel.output())
        self.say(f"Ask PyTorch what made y. It prints {names['y']}.")
        moves = []
        for key, group in self.nodes.items():
            new = self.code(names[key], 14, group[1].get_color()).move_to(group[1])
            moves.append(Transform(group[1], new))
        self.play(*moves, run_time=1.5)
        self.say(f"Every result has a grad_fn: {names['a']}, {names['b']}, {names['y']}.")
        self.mark_poster()
        self.say(f"The leaves get {names['x']}, where their gradient will be collected.")
        flips = []
        for (s, e), arrow in self.edges.items():
            back = self.edge(e, s, t.gradient_color)
            flips.append(Transform(arrow, back))
        self.play(*flips, run_time=1.5)
        links = n["links"]
        self.say("Each grad_fn's next_functions point back to its inputs.")
        self.say(f"From {names['y']} they lead to {' and '.join(links['y'])}.")
        same = n["same_leaf_node"]
        self.say(
            f"Both paths from x end in the same {names['x']} node: PyTorch checks this is {same}."
        )

    def backward(self) -> None:
        """y.backward(): gradients come back along the edges; x adds its two paths."""
        n, t = self.n, self.theme
        g = n["grads"]
        tags = {}
        for key in ("y", "b", "a", "w"):
            tags[key] = self.code(f"grad {fmt(g[key])}", 18, t.gradient_color).next_to(
                self.nodes[key], DOWN, buff=0.12
            )
        sum_tag = self.code(
            f"grad {fmt(n['via_mul'])} + {fmt(n['via_add'])} = {fmt(g['x'])}", 18, t.gradient_color
        ).next_to(self.nodes["x"], DOWN, buff=0.12)
        self.play(FadeIn(tags["y"]))
        self.say("Now y.backward(). It starts at y with gradient 1 and walks the arrows.")
        self.play(FadeIn(tags["b"]))
        self.play(FadeIn(tags["a"]))
        self.say(f"Through sin it is multiplied by cos(a): {fmt(g['a'])} at a.")
        self.play(FadeIn(tags["w"]))
        self.say(f"w gets x · {fmt(g['a'])} = {fmt(g['w'])}.")
        self.play(FadeIn(sum_tag))
        self.say(
            f"x gets one share through x · w, {fmt(n['via_mul'])}, and one through + x, "
            f"{fmt(n['via_add'])}."
        )
        self.say(f"Its AccumulateGrad node adds them: x.grad = {fmt(g['x'])}.")
        self.tags = VGroup(*tags.values(), sum_tag)

    def freed(self) -> None:
        """Storyboard 6: the graph is freed after backward."""
        n, t = self.n, self.theme
        parts = VGroup(*self.nodes.values(), *self.edges.values(), self.tags)
        self.play(parts.animate.set_opacity(0.15), run_time=2)
        self.say("Once backward finishes, PyTorch frees the graph and the values it saved for it.")
        error = VGroup(
            self.code("y.backward()  # again", 18),
            self.code(f"RuntimeError: {n['again']}", 16, t.error_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        error.move_to(UP * 2.5).align_to(LEFT * 6.6, LEFT)
        self.play(FadeIn(error))
        self.say("Call backward a second time and it refuses. Pass retain_graph=True to keep it.")
        self.clear()

    def by_hand(self) -> None:
        """A worked example: the same gradients by hand."""
        n, t = self.n, self.theme
        g = n["grads"]
        rows = self.block(
            "y = sin(x · w) + x,   x = 2,   w = 3",
            f"dy/da = cos(a) = cos(6) = {fmt(g['a'])}",
            f"dy/dw = x · cos(6) = 2 × {fmt(g['a'])} = {fmt(g['w'])}",
            f"dy/dx = w · cos(6) + 1 = 3 × {fmt(g['a'])} + 1 = {fmt(g['x'])}",
            f"path 1, through x · w: {fmt(n['via_mul'])}    path 2, the + x: {fmt(n['via_add'])}",
            size=21,
        ).move_to(UP * 0.4)
        rows[3].set_color(t.gradient_color)
        rows[4].set_color(t.muted_text_color)
        self.play(FadeIn(rows[:2]))
        self.say("Check the walk by hand. Everything flows through a = x · w = 6.")
        self.play(FadeIn(rows[2]))
        self.say(f"For w, the chain gives x times cos(6): {fmt(g['w'])}.")
        self.play(FadeIn(rows[3:]))
        self.say("For x, the path through x · w gives w times cos(6), and the + x path gives 1.")
        self.say(f"Together {fmt(g['x'])}, the same as x.grad.")
        self.say("backward did exactly this, node by node, from y back to the leaves.")
        self.clear()

    def saved(self) -> None:
        """Saved tensors, an in-place change that breaks them, and a non-leaf's grad."""
        n, t = self.n, self.theme
        mul, sn = n["saved"]["mul"], n["saved"]["sin"]
        rows = self.block(
            f"a.grad_fn._saved_self, _saved_other   # {fmt(mul[0])}, {fmt(mul[1])}",
            f"b.grad_fn._saved_self                 # {fmt(sn)}   (a, for cos(a))",
            "a = x * 3;  b = torch.sin(a);  a.mul_(2);  b.backward()",
            "# RuntimeError: " + n["inplace"].split(" has been")[0],
            "# has been" + n["inplace"].split(" has been")[1],
            f"a.grad after backward   # None: {n['non_leaf_none']}   a is not a leaf",
            size=19,
        ).move_to(UP * 0.4)
        rows[3].set_color(t.error_color)
        rows[4].set_color(t.error_color)
        rows[5].set_color(t.highlight_color)
        self.play(FadeIn(rows[:2]))
        self.say("To multiply by cos(a) later, sin's node keeps a copy of a: 6.")
        self.say("x · w keeps both x and w, because each one's gradient needs the other.")
        self.say("Those saved values are what the graph holds in memory until backward.")
        self.play(FadeIn(rows[2:5]))
        self.say("Edge case: change a in place after sin used it, and backward stops.")
        self.say("The saved a is no longer the a that sin saw, so the gradient would be wrong.")
        self.say("PyTorch counts every in-place change, so it notices and refuses.")
        self.play(FadeIn(rows[5]))
        self.say("And only leaves keep a .grad. Call a.retain_grad() to keep one in the middle.")
        self.clear()

    def accumulate(self) -> None:
        """Gradients add up over backward calls; zero_grad clears them."""
        n, t = self.n, self.theme
        first, second = n["accum"]
        rows = self.block(
            f"y.backward(retain_graph=True)   # x.grad = {fmt(first)}",
            f"y.backward()                    # x.grad = {fmt(second)}",
            "# for every batch:",
            "optimizer.zero_grad()            # start each step from 0",
            "loss = model(batch); loss.backward(); optimizer.step()",
            size=20,
        ).move_to(UP * 0.4)
        rows[1].set_color(t.error_color)
        rows[3].set_color(t.highlight_color)
        self.play(FadeIn(rows[:2]))
        self.say("AccumulateGrad lives up to its name. Run backward twice, and x.grad doubles.")
        self.say(f"{fmt(first)} becomes {fmt(second)}. The new gradient is added, not stored.")
        self.play(FadeIn(rows[2:]))
        self.say("That is why every training loop calls zero_grad before backward.")
        self.say("Forget it, and each step uses the sum of all past gradients.")
        self.say("Sometimes that is on purpose: add up several small batches, then step once.")
        self.clear()

    def dynamic(self) -> None:
        """No recording, and a graph that changes with the data."""
        n, t = self.n, self.theme
        quiet = n["no_grad"][0]
        quiet_rows = self.block(
            f"with torch.no_grad(): z = x * w   # z.grad_fn is None: {quiet}",
            f"x.detach() * 3   # grad_fn is None: {n['detached']}",
            size=20,
        )
        branch_rows = self.block(
            "def f(v): return v * 2 if v > 0 else -v",
            f"f(torch.tensor(1., requires_grad=True)).grad_fn   # {n['branch'][1.0]}",
            f"f(torch.tensor(-1., requires_grad=True)).grad_fn  # {n['branch'][-1.0]}",
            size=20,
        )
        rows = VGroup(*quiet_rows, *branch_rows)
        VGroup(quiet_rows, branch_rows).arrange(DOWN, aligned_edge=LEFT, buff=0.7).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Inside torch.no_grad, or after detach, nothing is recorded: no grad_fn at all.")
        self.say("That is how evaluation runs without spending memory on a graph.")
        self.play(FadeIn(rows[2:]))
        rows[3:].set_color(t.highlight_color)
        self.say("And the graph isn't fixed. Here an if picks the operation.")
        self.say("So each call records a different graph: MulBackward0 once, NegBackward0 next.")
        self.say("PyTorch builds the graph fresh on every forward pass. That is define-by-run.")
        self.play(FadeOut(rows))

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("each operation adds a node while the code runs", 26),
            self.words("results have a grad_fn; leaves have AccumulateGrad", 26),
            self.words("next_functions point back to the inputs", 26),
            self.words("a tensor used twice gets the sum of both paths", 26),
            self.words("nodes save inputs; gradients add up until zero_grad", 26),
            self.words(
                "the graph is rebuilt every forward and freed after backward",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Reverse mode, D.08, is the walk over this graph, done in the right order.")
        self.wait(1)
