"""D.11 Graph control: leaves, accumulation, detach and no-grad.

Goal: only leaves that require grad get a .grad, and backward() adds into it
rather than replacing it. That is deliberate: several backward calls on
micro-batches add up to the gradient of the whole batch. zero_grad() empties
the bucket, by setting .grad to None. detach() cuts an edge, so gradient
flows only along the paths left uncut. no_grad and inference_mode stop
recording altogether.

Misunderstanding it corrects: that detach() makes a copy. It returns a new
tensor that shares the same memory and only drops out of the graph: change
it in place and the original changes too.

Steps: a leaf w with an empty .grad bucket; three backward calls on 2w
filling it to 2, 4 and 6; zero_grad emptying it to None, and set_to_none=False
leaving a 0; four micro-batches whose scaled losses add up to the
full-batch gradient; the scaling worked out by hand on four numbers, and
what forgetting it does; z = (w·w).detach()·w,
the cut edge, and a gradient of 1 instead of 3; a detached tensor written in
place, and the original changing; a non-leaf with no .grad, and retain_grad;
an int tensor that can't require grad; no_grad, enable_grad inside it, and
inference_mode tensors refused by autograd; freezing the first layer of a
small network with requires_grad_(False), as in fine-tuning.

Design choices: .grad is drawn as a bucket whose level is the value PyTorch
holds after each call, so accumulation is a level that rises, not a number
that changes. A cut edge is drawn dashed with a cross on it.

Sources: PyTorch docs for ``Tensor.backward``, ``Tensor.grad``,
``Tensor.is_leaf``, ``Tensor.retain_grad``, ``Tensor.detach``,
``torch.no_grad``, ``torch.enable_grad``, ``torch.inference_mode`` and
``Optimizer.zero_grad`` (``set_to_none``) and ``Tensor.requires_grad_``.
Encyclopedia entry D.11, https://deepmanim.org/concepts/d11.

Render it with:

    manim -qm gallery/d11_graph_control.py GraphControlFilm
"""

from __future__ import annotations

import textwrap
import warnings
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
    DashedLine,
    FadeIn,
    FadeOut,
    Line,
    Polygon,
    Rectangle,
    RoundedRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

CALLS = 3
FULL = 6.0  # the bucket's height in gradient units
SEED = 0
BATCH, MICRO = 8, 4
HAND_X = [1.0, 2.0, 3.0, 4.0]


def d11_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    w = torch.tensor(1.0, requires_grad=True)
    levels = []
    for _ in range(CALLS):
        (2 * w).backward()
        assert w.grad is not None
        levels.append(w.grad.item())
    opt = torch.optim.SGD([w], lr=0.1)
    opt.zero_grad()
    emptied = w.grad

    torch.manual_seed(SEED)
    weights = torch.randn(3, requires_grad=True)
    xs, ys = torch.randn(BATCH, 3), torch.randn(BATCH)
    full = torch.autograd.grad(((xs @ weights - ys) ** 2).mean(), weights)[0]
    size = BATCH // MICRO
    for k in range(MICRO):
        xb, yb = xs[size * k : size * (k + 1)], ys[size * k : size * (k + 1)]
        (((xb @ weights - yb) ** 2).mean() / MICRO).backward()
    assert weights.grad is not None

    v = torch.tensor(1.0, requires_grad=True)
    ((v * v).detach() * v).backward()
    u = torch.tensor(1.0, requires_grad=True)
    (u * u * u).backward()
    assert v.grad is not None and u.grad is not None

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x.detach()
    same_memory = y.data_ptr() == x.data_ptr()
    y[0] = 100.0

    a = torch.tensor(2.0, requires_grad=True)
    b = a * 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (b * b).backward()
        missing = b.grad
    a2 = torch.tensor(2.0, requires_grad=True)
    b2 = a2 * 3
    b2.retain_grad()
    (b2 * b2).backward()
    assert b2.grad is not None

    dt = torch.float64
    hx = torch.tensor(HAND_X, dtype=dt)
    hw = torch.tensor(1.0, dtype=dt, requires_grad=True)
    ((hw * hx) ** 2).mean().backward()
    assert hw.grad is not None
    hand_full = hw.grad.item()
    hw.grad = None
    hand_steps = []
    for xb in (hx[:2], hx[2:]):
        (((hw * xb) ** 2).mean() / 2).backward()
        hand_steps.append(hw.grad.item())
    hw.grad = None
    for xb in (hx[:2], hx[2:]):
        ((hw * xb) ** 2).mean().backward()
    unscaled = hw.grad.item()

    zw = torch.tensor(1.0, requires_grad=True)
    (2 * zw).backward()
    torch.optim.SGD([zw], lr=0.1).zero_grad(set_to_none=False)
    assert zw.grad is not None
    kept_zero = zw.grad.item()

    try:
        torch.tensor(1, requires_grad=True)
        int_refused = ""
    except RuntimeError as e:
        int_refused = str(e)

    torch.manual_seed(SEED)
    net = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 1))
    for p in net[0].parameters():
        p.requires_grad_(False)
    net(torch.randn(2, 4)).sum().backward()
    frozen_grad = net[0].weight.grad
    trained_grad = net[1].weight.grad is not None
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    total = sum(p.numel() for p in net.parameters())

    with torch.no_grad():
        quiet = a * 3
        with torch.enable_grad():
            loud = a * 3
    with torch.inference_mode():
        frozen = torch.ones(2) * 2
    try:
        (frozen * a).sum().backward()
        refused = ""
    except RuntimeError as e:
        refused = str(e).split(". ")[0]
    return {
        "hand_full": hand_full,
        "hand_steps": hand_steps,
        "unscaled": unscaled,
        "kept_zero": kept_zero,
        "int_refused": int_refused,
        "frozen_none": frozen_grad is None,
        "trained_grad": trained_grad,
        "trainable": trainable,
        "total": total,
        "levels": levels,
        "emptied": emptied,
        "full": full,
        "accumulated": weights.grad.clone(),
        "accumulation_same": bool(torch.allclose(full, weights.grad)),
        "detached_grad": v.grad.item(),
        "whole_grad": u.grad.item(),
        "same_memory": same_memory,
        "after_write": x.detach().tolist(),
        "y_requires_grad": y.requires_grad,
        "leaf": (a.is_leaf, b.is_leaf),
        "missing": missing,
        "retained": b2.grad.item(),
        "quiet": quiet.requires_grad,
        "loud": loud.requires_grad,
        "inference": frozen.is_inference(),
        "refused": refused,
    }


def vec(t: Any) -> str:
    """A vector as (a, b, …), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in torch.as_tensor(t).tolist()) + ")"


class GraphControlFilm(Film):
    """The D.11 film: the .grad bucket, and the tools that stop gradient."""

    film_id = "d11_graph_control"
    title = "D.11  Graph control: leaves, accumulation, detach and no-grad"

    def construct(self) -> None:
        """Play the film."""
        self.n = d11_numbers()
        self.theme = get_theme()
        self.promise()
        self.bucket_beat()
        self.micro_batches()
        self.by_hand()
        self.scissors()
        self.shared_memory()
        self.non_leaf()
        self.no_recording()
        self.freezing()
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
            self.words("backward() adds into .grad. It never replaces it.", 30),
            self.words(
                "detach and no_grad decide where gradient may flow.", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say(
            "These rules cause most training bugs. We draw .grad as a bucket and watch it fill."
        )
        self.say("Then we cut edges, stop recording, and freeze part of a network.")
        self.play(FadeOut(lines))

    # 1 to 3. The bucket.
    def level(self, value: float) -> Rectangle:
        """The gradient inside the bucket, as a filled rectangle."""
        t = self.theme
        h = max(value, 0.0) / FULL * self.depth
        fill = Rectangle(width=self.width - 0.1, height=max(h, 0.001), stroke_width=0)
        fill.set_fill(t.gradient_color, opacity=0.75 if value > 0 else 0)
        return fill.move_to(self.floor, aligned_edge=DOWN)

    def bucket_beat(self) -> None:
        """Storyboard 1 to 3: three backward calls, then zero_grad."""
        n, t = self.n, self.theme
        g = t.gradient_color
        self.width, self.depth = 1.8, 3.0
        base = np.array([2.6, -1.7, 0.0])
        self.floor = base
        cup = Polygon(
            base + LEFT * self.width / 2 + UP * self.depth,
            base + LEFT * self.width / 2,
            base + RIGHT * self.width / 2,
            base + RIGHT * self.width / 2 + UP * self.depth,
            color=t.text_color,
            stroke_width=4,
        )
        ticks = VGroup(
            *(
                self.code(fmt(v), 18).next_to(
                    base + RIGHT * self.width / 2 + UP * v / FULL * self.depth, RIGHT, buff=0.15
                )
                for v in (2, 4, 6)
            )
        )
        leaf = RoundedRectangle(
            width=2.2, height=0.9, corner_radius=0.15, color=t.int_color, stroke_width=3
        )
        leaf.add(self.code("w = 1.0", 22, t.int_color).move_to(leaf))
        leaf.move_to(LEFT * 3.6 + UP * 0.3)
        link = Arrow(
            leaf.get_right(),
            cup.get_left() + UP * self.depth * 0.3,
            buff=0.15,
            color=t.stroke_color,
        )
        name = self.code("w.grad", 22, g).next_to(cup, DOWN, buff=0.2)
        readout = (
            self.code("None", 26, t.muted_text_color).next_to(cup, LEFT, buff=0.6).shift(DOWN * 0.6)
        )
        self.play(
            FadeIn(leaf), Create(cup), FadeIn(ticks), FadeIn(name), Create(link), FadeIn(readout)
        )
        self.say("A leaf w with requires_grad=True. Its .grad starts empty: None.")
        fill = self.level(0.0)
        self.add(fill)
        code = self.code("(2 * w).backward()", 24).move_to(LEFT * 3.6 + DOWN * 1.2)
        self.play(FadeIn(code))
        for k, v in enumerate(n["levels"]):
            new = self.level(v)
            text = self.code(fmt(v), 26, g).move_to(readout)
            self.play(fill.animate.become(new), readout.animate.become(text), run_time=1.2)
            if k == 0:
                self.say(f"Call backward once. d(2w)/dw = 2, so the bucket holds {fmt(v)}.")
            elif k == 1:
                self.say(f"Call it again. The new 2 is added, not swapped in: {fmt(v)}.")
                self.mark_poster()
            else:
                self.say(f"A third time: {fmt(v)}. Three calls, three pours.")
        zero = self.code("optimizer.zero_grad()", 24, t.highlight_color).move_to(code)
        empty = self.code(str(n["emptied"]), 26, t.muted_text_color).move_to(readout)
        self.play(code.animate.become(zero))
        self.play(fill.animate.become(self.level(0.0)), readout.animate.become(empty))
        self.say("zero_grad empties it. Since PyTorch 2.0 it sets .grad to None rather than to 0.")
        self.say("Training loops call it every step, so each step starts from an empty bucket.")
        self.say("Without it, the third step would push with 6 instead of 2.")
        self.say(f"With set_to_none=False it leaves a {fmt(n['kept_zero'])} in the bucket instead.")
        self.say("Same effect on the next step, a little more memory.")
        self.clear()

    def micro_batches(self) -> None:
        """Gradient accumulation: four scaled micro-batches add up to the full batch."""
        n, t = self.n, self.theme
        rows = self.block(
            f"full batch of {BATCH}:  grad {vec(n['full'])}",
            f"{MICRO} micro-batches of {BATCH // MICRO}, loss / {MICRO} each, no zero_grad between",
            f"accumulated .grad:  {vec(n['accumulated'])}",
            f"torch.allclose  # {n['accumulation_same']}",
            size=22,
        ).move_to(UP * 0.5)
        rows[2].set_color(t.gradient_color)
        self.play(FadeIn(rows[0]))
        self.say("Adding up is deliberate. Say a batch of 8 doesn't fit in memory.")
        self.play(FadeIn(rows[1]))
        self.say(
            f"Run it as {MICRO} micro-batches of {BATCH // MICRO}, each loss divided by {MICRO}."
        )
        self.say("Call backward on each one, and don't zero the bucket in between.")
        self.play(FadeIn(rows[2:]))
        self.say("The bucket ends up holding the full-batch gradient.")
        self.say("That is gradient accumulation: big batches on a small GPU.")
        self.clear()

    def by_hand(self) -> None:
        """A worked example: why each micro-batch loss is divided."""
        n, t = self.n, self.theme
        s1, s2 = n["hand_steps"]
        rows = self.block(
            "loss = mean((w · x)²),  w = 1,  x = [1, 2, 3, 4]",
            f"full batch: d/dw = mean(2 w x²) = 2 (1 + 4 + 9 + 16) / 4 = {fmt(n['hand_full'])}",
            f"[1, 2]: 2 (1 + 4) / 2 = 5,   divided by 2  ->  bucket {fmt(s1)}",
            f"[3, 4]: 2 (9 + 16) / 2 = 25, divided by 2  ->  bucket {fmt(s2)}",
            f"without the division: 5 + 25 = {fmt(n['unscaled'])}",
            size=21,
        ).move_to(UP * 0.4)
        rows[3].set_color(t.gradient_color)
        rows[4].set_color(t.error_color)
        self.play(FadeIn(rows[:2]))
        self.say("Why divide each loss? Work it out on four numbers.")
        self.say(f"Over all four at once, the gradient is {fmt(n['hand_full'])}.")
        self.play(FadeIn(rows[2:4]))
        self.say(
            f"In two halves, each divided by 2, the bucket fills to {fmt(s1)}, then {fmt(s2)}."
        )
        self.play(FadeIn(rows[4]))
        self.say(
            f"Forget the division and it reaches {fmt(n['unscaled'])}: double. "
            "Each half took its own mean."
        )
        self.clear()

    # 4. Detach.
    def scissors(self) -> None:
        """Storyboard 4: detach cuts one path."""
        n, t = self.n, self.theme
        g = t.gradient_color

        def box(text: str, color: str, spot: np.ndarray) -> VGroup:
            label = self.code(text, 22, color)
            rect = RoundedRectangle(
                width=label.width + 0.5,
                height=0.85,
                corner_radius=0.15,
                color=color,
                stroke_width=3,
            )
            return VGroup(rect, label.move_to(rect)).move_to(spot)

        w = box("w = 1", t.int_color, LEFT * 5.0)
        sq = box("w · w", t.forward_color, LEFT * 1.8 + UP * 1.4)
        cut = box(".detach()", t.forward_color, RIGHT * 1.2 + UP * 1.4)
        z = box("z = (w · w).detach() · w", t.forward_color, RIGHT * 1.6 + DOWN * 1.0)
        a1 = Arrow(w.get_right(), sq.get_left(), buff=0.1, color=t.stroke_color)
        a2 = Arrow(sq.get_right(), cut.get_left(), buff=0.1, color=t.stroke_color)
        a3 = Arrow(cut.get_bottom(), z.get_top() + RIGHT * 0.4, buff=0.1, color=t.stroke_color)
        a4 = Arrow(w.get_right(), z.get_left(), buff=0.1, color=t.stroke_color)
        self.play(FadeIn(VGroup(w, sq, cut, z)), Create(VGroup(a1, a2, a3, a4)))
        self.say("Now z = (w · w).detach() · w. w reaches z along two paths.")
        dashed = DashedLine(a3.get_start(), a3.get_end(), color=t.error_color)
        mid = a3.get_center()
        cross = VGroup(
            Line(
                mid + UP * 0.2 + LEFT * 0.2,
                mid + DOWN * 0.2 + RIGHT * 0.2,
                color=t.error_color,
                stroke_width=6,
            ),
            Line(
                mid + UP * 0.2 + RIGHT * 0.2,
                mid + DOWN * 0.2 + LEFT * 0.2,
                color=t.error_color,
                stroke_width=6,
            ),
        )
        self.play(FadeOut(a3), Create(dashed), Create(cross))
        self.say("detach keeps the value but cuts the edge. Gradient can't flow back through it.")
        self.play(a4.animate.set_color(g).set_stroke(width=6))
        result = VGroup(
            self.code(f"w.grad  # {fmt(n['detached_grad'])}", 24, g),
            self.code(f"without detach, (w·w·w)' = {fmt(n['whole_grad'])}", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        result.move_to(LEFT * 3.6 + DOWN * 2.0)
        self.play(FadeIn(result))
        self.say(
            f"Only the direct path counts: w.grad = w · w = {fmt(n['detached_grad'])}, "
            f"not the {fmt(n['whole_grad'])} of w³."
        )
        self.say("In w · w · w every copy of w counts, and the three paths give 3w² = 3.")
        self.say("detach is how you freeze part of a model, or stop a target from being trained.")
        self.clear()

    def shared_memory(self) -> None:
        """The misconception: detach shares memory."""
        n, t = self.n, self.theme
        rows = self.block(
            "x = torch.tensor([1., 2., 3.], requires_grad=True)",
            f"y = x.detach()   # y.requires_grad: {n['y_requires_grad']}",
            f"y.data_ptr() == x.data_ptr()  # {n['same_memory']}",
            "y[0] = 100.",
            f"x  # {vec(n['after_write'])}",
            size=22,
        ).move_to(UP * 0.5)
        rows[4].set_color(t.error_color)
        self.play(FadeIn(rows[:2]))
        self.say("A common mistake: treating detach as a copy.")
        self.play(FadeIn(rows[2]))
        self.say("It isn't. y points at the same memory as x; it only leaves the graph.")
        self.play(FadeIn(rows[3:]))
        self.say("Write into y, and x changes too. For a real copy, use x.detach().clone().")
        self.say("That sharing is also why detach is free: nothing is copied.")
        self.clear()

    def non_leaf(self) -> None:
        """Only leaves keep .grad; retain_grad asks for more."""
        n, t = self.n, self.theme
        leaf_a, leaf_b = n["leaf"]
        rows = self.block(
            "a = torch.tensor(2., requires_grad=True);  b = a * 3",
            f"a.is_leaf, b.is_leaf  # {leaf_a}, {leaf_b}",
            f"(b * b).backward();  b.grad  # {n['missing']}, with a warning",
            f"b.retain_grad() first  →  b.grad  # {fmt(n['retained'])}",
            size=22,
        ).move_to(UP * 0.5)
        rows[2].set_color(t.error_color)
        rows[3].set_color(t.gradient_color)
        self.play(FadeIn(rows[:2]))
        self.say("Only leaves get a bucket. b = a · 3 is made by an operation, so it isn't a leaf.")
        self.play(FadeIn(rows[2:]))
        self.say(
            f"After backward, b.grad is {n['missing']}. Call b.retain_grad() first if you want it."
        )
        self.say(
            f"Its gradient, 2b = {fmt(n['retained'])}, was passed on to a and then dropped, "
            "to save memory."
        )
        self.clear()

    # 5. No recording.
    def no_recording(self) -> None:
        """Storyboard 5: no_grad, enable_grad and inference_mode."""
        n, t = self.n, self.theme
        rows = self.block(
            "with torch.no_grad():",
            f"q = a * 3   # q.requires_grad: {n['quiet']}",
            "with torch.enable_grad():   (inside no_grad)",
            f"r = a * 3   # r.requires_grad: {n['loud']}",
            "with torch.inference_mode(): t = torch.ones(2) * 2",
            "(t * a).sum().backward()",
            *(textwrap.wrap(f"# RuntimeError: {n['refused']}", 58)),
            size=20,
        ).move_to(UP * 0.4)
        for k in (1, 3):
            rows[k].shift(RIGHT * 0.6)
        for line in rows[6:]:
            line.set_color(t.error_color)
        self.play(FadeIn(rows[:2]))
        self.say("Inside torch.no_grad the values are computed, but nothing is recorded.")
        self.say("That is how a model is evaluated: no graph, so far less memory.")
        self.play(FadeIn(rows[2:4]))
        self.say("enable_grad switches recording back on inside it, for one block.")
        self.play(FadeIn(rows[4:]))
        self.say("inference_mode goes further and skips more bookkeeping.")
        self.say("The price: its tensors can never be used by autograd later.")
        self.say("Use it to serve a trained model. Anything you may train later wants no_grad.")
        self.clear()

    def freezing(self) -> None:
        """Edge case and deep-learning use: what can require grad, and freezing a layer."""
        n, t = self.n, self.theme
        rows = self.block(
            "torch.tensor(1, requires_grad=True)",
            "# RuntimeError: Only Tensors of floating point and complex dtype",
            "# can require gradients",
            "net = Sequential(Linear(4, 3), Linear(3, 1))",
            "for p in net[0].parameters(): p.requires_grad_(False)",
            "net(x).sum().backward()",
            f"net[0].weight.grad  # None: {n['frozen_none']}",
            f"net[1].weight.grad  # filled: {n['trained_grad']}",
            f"trainable numbers: {n['trainable']} of {n['total']}",
            size=20,
        ).move_to(UP * 0.4)
        rows[1].set_color(t.error_color)
        rows[2].set_color(t.error_color)
        rows[6].set_color(t.highlight_color)
        rows[7].set_color(t.gradient_color)
        self.play(FadeIn(rows[:3]))
        self.say("Edge case: an int tensor can't require grad. Gradients need floats.")
        self.play(FadeIn(rows[3:6]))
        self.say("One more use: freezing. Switch requires_grad off for the first layer's weights.")
        self.play(FadeIn(rows[6:]))
        self.say(
            "Its bucket stays empty, so the optimizer leaves it alone. The last layer still learns."
        )
        self.say(
            f"Only {n['trainable']} of {n['total']} numbers train. "
            "Fine-tuning a big model works like this."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("only leaves with requires_grad get a .grad", 26),
            self.words("backward() adds into it; zero_grad() sets it to None", 26),
            self.words("micro-batches add up to the full-batch gradient", 26),
            self.words("detach cuts an edge; no_grad stops recording", 26),
            self.words("requires_grad_(False) freezes a layer", 26),
            self.words("detach shares memory: it is not a copy", 26, self.theme.highlight_color),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Most gradient bugs are one of these rules, forgotten.")
        self.wait(1)
